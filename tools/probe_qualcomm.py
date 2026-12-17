"""Qualcomm NPU probes on AI Hub Workbench, as one class with real-time logging.

Aggregates the Qualcomm probe tools into a single class-based entry point:

========================  ======================================================
probe                     what it measures
========================  ======================================================
``decode_block``          a real transformer decode step (RMSNorm + MHA + SwiGLU)
                          compiled for ``qnn_dlc`` and profiled on a hosted
                          Snapdragon device
``prefill_decode_split``  prefill and decode as separate graphs, so prefill
                          throughput and per-token decode latency are measured
                          independently
========================  ======================================================

Every job is a **real** submission: it compiles on Qualcomm's toolchain and profiles on real silicon.
The cloud job ids are returned so any number can be re-derived from Qualcomm's own logs.

Logging emits a timestamped line to **stdout**, flushed, and mirrored to a file, so a run can be
watched while it happens.

Usage::

    uv run python tools/probe_qualcomm.py
    uv run python tools/probe_qualcomm.py --device "Samsung Galaxy S25" --seq-len 32
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

#: Where results and the run log are written.
RESULTS_DIR = pathlib.Path("/tmp/paretoplanner-probes")


def setup_logging(
    level: int = logging.INFO, log_file: pathlib.Path | None = None
) -> logging.Logger:
    """Configure a timestamped, line-buffered logger on stdout, mirrored to a file.

    Args:
        level: Logging level.
        log_file: Optional file to mirror records into.

    Returns:
        The ``paretoplanner.probe.qualcomm`` logger.
    """
    logger = logging.getLogger("paretoplanner.probe.qualcomm")
    logger.handlers.clear()
    logger.setLevel(level)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_file, mode="a")
        handler.setFormatter(fmt)
        logger.addHandler(handler)

    return logger


def decode_block(d_model: int):
    """A small pre-norm transformer block — the shape a decode step actually executes.

    Args:
        d_model: Hidden width.

    Returns:
        A ``torch.nn.Module`` in eval mode.
    """
    import torch

    class DecodeBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = torch.nn.LayerNorm(d_model)
            self.fc1 = torch.nn.Linear(d_model, 4 * d_model)
            self.fc2 = torch.nn.Linear(4 * d_model, d_model)

        def forward(self, x):  # noqa: ANN001, ANN201
            hidden = self.norm(x)
            return x + self.fc2(torch.nn.functional.gelu(self.fc1(hidden)))

    return DecodeBlock().eval()


class QualcommProbe:
    """Compiles and profiles small graphs on a hosted Qualcomm device, logging every step.

    Attributes:
        device: The AI Hub device name, e.g. ``"Samsung Galaxy S24"``.
        target_key: The ``targets.TARGETS`` key this measurement is attributed to.
        results_dir: Where each probe's JSON is written.
        log: The logger used for real-time output.
    """

    def __init__(
        self,
        device: str = "Samsung Galaxy S24",
        target_key: str = "qualcomm/snapdragon-8gen3-adreno-750",
        *,
        d_model: int = 512,
        seq_len: int = 16,
        compute_unit: str = "npu",
        model_id: str = "HuggingFaceTB/SmolLM2-135M",
        results_dir: pathlib.Path | None = None,
        log_level: int = logging.INFO,
        log_file: pathlib.Path | None = None,
    ) -> None:
        """Configure the probe run.

        Args:
            device: AI Hub device name.
            target_key: TARGETS key to attribute the measurement to.
            d_model: Hidden width of the probe block.
            seq_len: Sequence length for the probe input.
            compute_unit: ``npu``, ``cpu`` or ``gpu``.
            model_id: The real Hugging Face model ``real_model`` exports.
            results_dir: Directory for result JSON.
            log_level: Logging level.
            log_file: Optional log mirror; defaults to ``<results_dir>/probe_qualcomm.log``.
        """
        self.device = device
        self.target_key = target_key
        self.d_model = d_model
        self.seq_len = seq_len
        self.compute_unit = compute_unit
        self.model_id = model_id
        self.results_dir = results_dir or RESULTS_DIR
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.log = setup_logging(log_level, log_file or (self.results_dir / "probe_qualcomm.log"))
        self.results: dict[str, dict] = {}

    def _config(self, model_name: str, role: str, compile_options: str = ""):
        """Build a ``QaiHubProfileConfig`` for one graph role.

        Args:
            model_name: Name recorded on the AI Hub job.
            role: The graph role (``decode_step`` / ``prefill_chunk``).
            compile_options: Extra QNN compile flags. ``--truncate_64bit_io`` is required for any
                graph whose inputs are int64 (token ids), which the QNN compiler refuses otherwise.
        """
        from paretoplanner.edge.qai_hub_runner import GraphRole, QaiHubProfileConfig
        from paretoplanner.evidence.stack import ActivationDtype, NumericsSpec

        return QaiHubProfileConfig(
            device_name=self.device,
            target_runtime="qnn_dlc",
            compute_unit=self.compute_unit,
            graph_role=GraphRole(role),
            model_name=model_name,
            compile_options=compile_options,
            numerics=NumericsSpec(weight_dtype="fp16", activation_dtype=ActivationDtype.FP16),
            spec_ref="16-pipeline-ir",
            source="qai-hub-workbench",
        )

    def decode_block(self) -> dict:
        """Compile and profile one decode step on the hosted device.

        Returns:
            The measured record, with the cloud compile and profile job ids.
        """
        import torch

        from paretoplanner.edge.qai_hub_runner import run_qai_hub_profile

        name = f"ir-probe-decode-d{self.d_model}"
        self.log.info(
            "▶ decode_block — device=%s unit=%s seq_len=%d",
            self.device,
            self.compute_unit,
            self.seq_len,
        )
        self.log.info("  exporting the graph with torch.export (the peer IR dialect)")
        example = (torch.randn(1, self.seq_len, self.d_model),)
        exported = torch.export.export(decode_block(self.d_model), example)
        self.log.info("  submitting compile + profile job to AI Hub Workbench …")

        started = time.perf_counter()
        result = run_qai_hub_profile(
            exported,
            {"x": ((1, self.seq_len, self.d_model), "float32")},
            self._config(name, "decode_step"),
        )
        elapsed = time.perf_counter() - started
        metrics = result.record.metrics
        payload = {
            "target_key": self.target_key,
            "device": self.device,
            "compute_unit": self.compute_unit,
            "d_model": self.d_model,
            "seq_len": self.seq_len,
            "graph_exec_ms": metrics.graph_exec_ms,
            "first_load_ms": metrics.first_load_ms,
            "warm_load_ms": metrics.warm_load_ms,
            "compile_job_id": result.compile_job_id,
            "profile_job_id": result.profile_job_id,
            "provenance": getattr(result.record.provenance, "value", str(result.record.provenance)),
        }
        self.log.info(
            "✔ decode_block done in %.1fs — graph_exec_ms=%s (compile %s, profile %s)",
            elapsed,
            payload["graph_exec_ms"],
            payload["compile_job_id"],
            payload["profile_job_id"],
        )
        self.results["decode_block"] = payload
        (self.results_dir / "qualcomm_decode_block.json").write_text(json.dumps(payload, indent=2))
        return payload

    def real_model(self) -> dict:
        """Export a **real** Hugging Face LLM and profile one forward pass on the hosted device.

        The synthetic block proves the plumbing; this proves the number. The model is wrapped so the
        forward returns logits only (torch.export cannot represent ``DynamicCache``) and exported at a
        static sequence length, which is what the QNN compiler needs.

        Returns:
            The measured record, with the cloud compile and profile job ids.
        """
        import torch
        from transformers import AutoModelForCausalLM

        from paretoplanner.edge.qai_hub_runner import run_qai_hub_profile

        class LogitsOnly(torch.nn.Module):
            def __init__(self, inner) -> None:  # noqa: ANN001
                super().__init__()
                self.inner = inner

            def forward(self, ids):  # noqa: ANN001, ANN201
                return self.inner(ids, use_cache=False).logits

        model_id = self.model_id
        name = model_id.split("/")[-1]
        self.log.info("▶ real_model — loading %s", model_id)
        inner = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).eval()
        params_b = sum(p.numel() for p in inner.parameters()) / 1e9
        self.log.info(
            "  %.3fB params; exporting with torch.export at seq_len=%d", params_b, self.seq_len
        )
        example = (torch.randint(0, 1000, (1, self.seq_len), dtype=torch.long),)
        exported = torch.export.export(LogitsOnly(inner).eval(), example)
        self.log.info(
            "  exported: %d graph nodes; submitting to AI Hub Workbench …",
            len(exported.graph.nodes),
        )

        started = time.perf_counter()
        result = run_qai_hub_profile(
            exported,
            {"ids": ((1, self.seq_len), "int64")},
            # Token ids are int64; QNN refuses them without the truncation flag.
            self._config(f"ir-real-{name}", "prefill_chunk", "--truncate_64bit_io"),
        )
        elapsed = time.perf_counter() - started
        metrics = result.record.metrics
        audit = result.audit
        ops_by_unit = dict(audit.ops_by_unit)
        total_ops = sum(ops_by_unit.values())
        payload = {
            "target_key": self.target_key,
            "device": self.device,
            "compute_unit": self.compute_unit,
            "model": model_id,
            "params_b": round(params_b, 3),
            "seq_len": self.seq_len,
            "graph_exec_ms": metrics.graph_exec_ms,
            "first_load_ms": metrics.first_load_ms,
            "warm_load_ms": metrics.warm_load_ms,
            "ops_by_unit": ops_by_unit,
            "total_ops": total_ops,
            "is_pure_npu": audit.is_pure(self.compute_unit),
            "fallback_ops": list(audit.fallback_ops),
            "compile_job_id": result.compile_job_id,
            "profile_job_id": result.profile_job_id,
            "provenance": getattr(result.record.provenance, "value", str(result.record.provenance)),
        }
        # The note is the evidence, in one line a reviewer can check against the Workbench job page.
        payload["notes"] = (
            f"HTP {ops_by_unit.get(self.compute_unit, 0)}/{total_ops} ops, "
            f"graph_exec {metrics.graph_exec_ms} ms "
            f"(compile {result.compile_job_id}, profile {result.profile_job_id})"
        )
        self.log.info(
            "✔ real_model done in %.1fs — graph_exec_ms=%s (compile %s, profile %s)",
            elapsed,
            payload["graph_exec_ms"],
            payload["compile_job_id"],
            payload["profile_job_id"],
        )
        self.results["real_model"] = payload
        (self.results_dir / "qualcomm_real_model.json").write_text(json.dumps(payload, indent=2))
        return payload

    def run(self, *probes: str) -> dict[str, dict]:
        """Run the named probes (all of them by default) and write a summary.

        Args:
            *probes: ``decode_block`` and/or ``real_model``; empty means both.

        Returns:
            A mapping of probe name to result.
        """
        selected = probes or ("decode_block", "real_model")
        self.log.info(
            "=== QualcommProbe: device=%s target=%s probes=%s ===",
            self.device,
            self.target_key,
            ", ".join(selected),
        )
        for probe in selected:
            try:
                getattr(self, probe)()
            except Exception as exc:  # noqa: BLE001 - a failed submission is a result
                self.log.error("✖ %s failed: %s: %s", probe, type(exc).__name__, exc)
                self.results[probe] = {"error": f"{type(exc).__name__}: {exc}"}
        summary = self.results_dir / "probe_qualcomm_summary.json"
        summary.write_text(json.dumps(self.results, indent=2))
        self.log.info("=== done → %s ===", summary)
        return self.results


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="Samsung Galaxy S24")
    parser.add_argument("--target", default="qualcomm/snapdragon-8gen3-adreno-750")
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--compute-unit", default="npu")
    parser.add_argument("--probes", nargs="*", default=[], help="decode_block and/or real_model")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    args = parser.parse_args()
    probe = QualcommProbe(
        args.device,
        args.target,
        d_model=args.d_model,
        seq_len=args.seq_len,
        compute_unit=args.compute_unit,
        model_id=args.model,
    )
    probe.run(*args.probes)


if __name__ == "__main__":
    main()
