"""The commit↔ticket gate: a guard on the process, tested like any other code.

The guard exists because branch protection is unavailable on this private repository (GitHub returns 403 for
both `branches/main/protection` and `rulesets`), so "push to main" had nothing stopping it and eleven commits
landed unreviewed. These tests drive the checker against **real temporary git repositories**, because the part
that broke was the integration with git, not the message parsing.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest
from tools.check_commit_tickets import (
    Commit,
    check_commits,
    commits_in_range,
    load_tickets,
    main,
)

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------------------------
# Fixtures: a throwaway repository with real commits
# ---------------------------------------------------------------------------------------------


def _git(repo: pathlib.Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=False,
        env={
            "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@example.com",
            "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null",
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
            "HOME": str(repo),
        },
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture
def repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """A repository with one base commit, the tracked tooling, and room for the test's own commits."""
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "check_commit_tickets.py").write_text(
        (REPO_ROOT / "tools" / "check_commit_tickets.py").read_text()
    )
    (tmp_path / "file.txt").write_text("base\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "chore: base", "-m", "Refs: #1")
    return tmp_path


def _commit(repo: pathlib.Path, message: str, *, filename: str = "file.txt", content: str = "") -> str:
    (repo / filename).write_text(content or f"{filename}-{len(list(repo.iterdir()))}\n")
    _git(repo, "add", ".")
    # ``-m`` per paragraph: the first is the subject, the rest is the body.
    parts = message.split("\n\n")
    args = ["commit", "-q"]
    for part in parts:
        args += ["-m", part]
    _git(repo, *args)
    return _git(repo, "rev-parse", "HEAD").strip()


def _tickets(tmp_path: pathlib.Path, mapping: dict[int, str]) -> pathlib.Path:
    path = tmp_path / "tickets.json"
    path.write_text(json.dumps([{"number": n, "state": s} for n, s in mapping.items()]))
    return path


# ---------------------------------------------------------------------------------------------
# Message parsing and the three rules
# ---------------------------------------------------------------------------------------------


def test_a_conventional_commit_naming_an_open_ticket_passes(repo: pathlib.Path):
    sha = _commit(repo, "feat(edge): add the qnn adapter\n\nRefs: #33")
    report = check_commits(commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={33: "OPEN"})
    assert report.ok, report.violations
    assert report.checked[0].sha == sha
    assert report.checked[0].tickets() == (33,)


def test_a_commit_without_a_ticket_is_refused(repo: pathlib.Path):
    _commit(repo, "fix: retry the loader")
    report = check_commits(commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={})
    assert [v.reason for v in report.violations] == ["no_ticket"]


def test_a_commit_naming_a_closed_ticket_is_refused(repo: pathlib.Path):
    """Shipping to a finished ticket means the work has no owner."""
    _commit(repo, "feat: something\n\nCloses #31")
    report = check_commits(commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={31: "CLOSED"})
    assert [v.reason for v in report.violations] == ["closed_ticket"]
    assert "#31" in report.violations[0].detail


def test_a_commit_naming_a_ticket_that_does_not_exist_is_refused(repo: pathlib.Path):
    _commit(repo, "docs: note\n\nRefs: #9999")
    report = check_commits(commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={})
    assert [v.reason for v in report.violations] == ["unknown_ticket"]


def test_a_non_conventional_subject_is_refused_even_with_a_ticket(repo: pathlib.Path):
    _commit(repo, "updated stuff\n\nRefs: #33")
    report = check_commits(commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={33: "OPEN"})
    assert [v.reason for v in report.violations] == ["bad_subject"]


def test_several_tickets_in_one_message_are_all_checked(repo: pathlib.Path):
    _commit(repo, "test: cover the seam\n\nRefs: #33, #34")
    report = check_commits(
        commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={33: "OPEN", 34: "CLOSED"}
    )
    reasons = [v.reason for v in report.violations]
    assert reasons == ["closed_ticket"]


def test_a_merge_commit_is_exempt(repo: pathlib.Path):
    """A merge *is* the PR path, so it carries no ticket of its own."""
    _git(repo, "checkout", "-q", "-b", "feature")
    _commit(repo, "feat: work\n\nRefs: #33", filename="feature.txt")
    _git(repo, "checkout", "-q", "main")
    _commit(repo, "docs: readme\n\nRefs: #33", filename="readme.md")
    # ``git merge`` prints prose; the sha has to be read separately or the assertion is vacuous.
    _git(repo, "merge", "--no-ff", "-m", "Merge branch 'feature'", "feature")
    merge = _git(repo, "rev-parse", "HEAD").strip()
    report = check_commits(commits_in_range("HEAD~2", "HEAD", cwd=repo), tickets={33: "OPEN"})
    assert report.skipped_merges == 1
    assert all(commit.sha != merge for commit in report.checked)
    assert report.ok, report.violations


def test_the_report_renders_one_line_per_violation(repo: pathlib.Path):
    _commit(repo, "nope")
    report = check_commits(commits_in_range("HEAD~1", "HEAD", cwd=repo), tickets={})
    line = report.violations[0].describe()
    assert len(line.split()) >= 3
    assert report.violations[0].sha[:7] in line


def test_an_empty_range_is_reported_as_an_error(repo: pathlib.Path):
    from tools.check_commit_tickets import EmptyRangeError as GitError

    with pytest.raises(GitError, match="empty range"):
        commits_in_range("HEAD", "HEAD", cwd=repo)


# ---------------------------------------------------------------------------------------------
# The command line surface (what the hook and CI call)
# ---------------------------------------------------------------------------------------------


def test_cli_reads_tickets_from_a_file_and_exits_zero(repo: pathlib.Path, tmp_path: pathlib.Path):
    _commit(repo, "feat: thing\n\nRefs: #33")
    tickets = _tickets(tmp_path, {33: "OPEN"})
    code = main(
        ["--base", "HEAD~1", "--head", "HEAD", "--tickets", str(tickets), "--repo", str(repo)]
    )
    assert code == 0


def test_cli_exits_one_on_a_violation_and_names_it(repo: pathlib.Path, tmp_path: pathlib.Path, capsys):
    _commit(repo, "chore: nothing")
    tickets = _tickets(tmp_path, {})
    code = main(
        ["--base", "HEAD~1", "--head", "HEAD", "--tickets", str(tickets), "--repo", str(repo)]
    )
    assert code == 1
    out = capsys.readouterr().out
    assert "no_ticket" in out


def test_cli_json_output_is_machine_readable(repo: pathlib.Path, tmp_path: pathlib.Path, capsys):
    _commit(repo, "feat: thing\n\nRefs: #33")
    tickets = _tickets(tmp_path, {33: "OPEN"})
    code = main(
        ["--base", "HEAD~1", "--head", "HEAD", "--tickets", str(tickets), "--json", "--repo", str(repo)]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["checked"] == 1


def test_cli_tolerates_an_empty_range_only_when_asked(repo: pathlib.Path):
    assert main(["--base", "HEAD", "--head", "HEAD", "--allow-empty", "--repo", str(repo)]) == 0
    assert main(["--base", "HEAD", "--head", "HEAD", "--repo", str(repo)]) == 2


def test_allow_empty_does_not_excuse_a_bad_ref(repo: pathlib.Path):
    """The blocker: ``--allow-empty`` used to swallow every git error, so a bad base passed silently."""
    assert main(["--base", "no-such-ref", "--head", "HEAD", "--allow-empty", "--repo", str(repo)]) == 2


def test_an_empty_range_raises_its_own_type(repo: pathlib.Path):
    """``--allow-empty`` excuses exactly one condition; the type is what encodes that."""
    from tools.check_commit_tickets import EmptyRangeError

    with pytest.raises(EmptyRangeError):
        commits_in_range("HEAD", "HEAD", cwd=repo)


def test_allow_empty_with_json_stays_machine_readable(repo: pathlib.Path, capsys):
    code = main(["--base", "HEAD", "--head", "HEAD", "--allow-empty", "--json", "--repo", str(repo)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["checked"] == 0


def test_load_tickets_normalises_states(tmp_path: pathlib.Path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps([{"number": 1, "state": "open"}, {"number": 2, "state": "CLOSED"}]))
    assert load_tickets(path) == {1: "OPEN", 2: "CLOSED"}


def test_a_ticket_file_entry_without_a_state_is_refused(tmp_path: pathlib.Path):
    """Silently treating a missing state as OPEN is the "no silent defaults" violation."""
    path = tmp_path / "t.json"
    path.write_text(json.dumps([{"number": 5}]))
    with pytest.raises(ValueError, match="no 'state'"):
        load_tickets(path)


def test_a_bare_ticket_number_still_counts():
    """Demanding a keyword only teaches people to type a fake one."""
    commit = Commit(sha="a" * 40, subject="feat: x", body="#42 motivated this", parents=("b" * 40,))
    assert commit.tickets() == (42,)


def test_a_hex_colour_or_url_anchor_is_not_a_ticket():
    """`#000` and `…#12` would otherwise attribute work to a ticket nobody named."""
    commit = Commit(sha="a" * 40, subject="docs: paint it #000", body="see https://x.test/#12",
                    parents=("b" * 40,))
    assert commit.tickets() == ()


def test_a_cross_repo_reference_is_not_a_ticket_here():
    commit = Commit(sha="a" * 40, subject="fix: port", body="from other/repo#12", parents=("b" * 40,))
    assert commit.tickets() == ()


def test_keyword_form_wins_and_is_deduplicated():
    """A ``Refs:`` line is authoritative; prose elsewhere in the body is not a second owner."""
    commit = Commit(
        sha="a" * 40, subject="fix: y", body="Refs: #7, #7\n\nAlso mentions #3 in passing",
        parents=("b" * 40,),
    )
    assert commit.tickets() == (7,)


# ---------------------------------------------------------------------------------------------
# The hook itself
# ---------------------------------------------------------------------------------------------


HOOK = pathlib.Path(__file__).resolve().parents[2] / ".githooks" / "pre-push"
INSTALLER = pathlib.Path(__file__).resolve().parents[2] / "tools" / "install_git_hooks.sh"
ZERO = "0" * 40


def _run_hook(repo: pathlib.Path, stdin: str, **env_overrides: str) -> subprocess.CompletedProcess:
    """Execute the hook as git would: argv=remote, stdin=``<local ref> <sha> <remote ref> <sha>``."""
    env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        "HOME": str(repo),
        "PARETO_HOOK_SKIP_TESTS": "1",  # the ruff/pytest stage is covered by the suite running right now
        **env_overrides,
    }
    return subprocess.run(
        ["bash", str(HOOK), "origin"], cwd=repo, input=stdin, capture_output=True, text=True,
        check=False, env=env, timeout=180,
    )


def test_the_hook_refuses_a_push_to_main(repo: pathlib.Path):
    """Executed, not grepped: a bash syntax error or a commented-out check must fail this test."""
    sha = _git(repo, "rev-parse", "HEAD").strip()
    result = _run_hook(repo, f"refs/heads/main {sha} refs/heads/main {ZERO}\n")
    assert result.returncode == 1
    output = result.stderr + result.stdout
    assert "refused" in output.lower()
    assert "main" in output
    # The refusal must teach the sanctioned path, not just say no.
    assert "git checkout -b" in output and "pull request" in output.lower()


def test_the_hook_refuses_master_and_release_branches_too(repo: pathlib.Path):
    sha = _git(repo, "rev-parse", "HEAD").strip()
    for branch in ("refs/heads/master", "refs/heads/release/1.0"):
        result = _run_hook(repo, f"{branch} {sha} {branch} {ZERO}\n")
        assert result.returncode == 1, branch


def test_the_hook_runs_the_checker_and_names_the_ticket_it_could_not_verify(repo: pathlib.Path):
    """A feature branch reaches the checker; the fixture repo is not on GitHub, so the lookup is blind.

    The point of the assertion is that the refusal comes from the checker with the ticket number in it —
    a bash error or a missing tool would produce neither.
    """
    _git(repo, "checkout", "-q", "-b", "feat/ok")
    sha = _commit(repo, "feat: work\n\nRefs: #1")
    result = _run_hook(repo, f"refs/heads/feat/ok {sha} refs/heads/feat/ok {ZERO}\n")
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "#1" in output
    assert "unknown_ticket" in output or "could not read" in output


def test_the_hook_refuses_a_commit_that_names_no_ticket(repo: pathlib.Path):
    _git(repo, "checkout", "-q", "-b", "feat/unticketed")
    sha = _commit(repo, "feat: work with no ticket")
    result = _run_hook(repo, f"refs/heads/feat/unticketed {sha} refs/heads/feat/unticketed {ZERO}\n")
    assert result.returncode == 1
    assert "no_ticket" in result.stdout


def test_the_hook_ignores_a_branch_deletion(repo: pathlib.Path):
    """Routine cleanup must not pay for a lint and a test run — that is what pushes people to the bypass."""
    result = _run_hook(
        repo, f"(delete) {ZERO} refs/heads/gone {_git(repo, 'rev-parse', 'HEAD').strip()}\n"
    )
    assert result.returncode == 0
    assert "only deletions" in result.stdout


def test_the_bypass_is_loud_and_only_on_an_explicit_variable(repo: pathlib.Path):
    sha = _git(repo, "rev-parse", "HEAD").strip()
    result = _run_hook(repo, f"refs/heads/main {sha} refs/heads/main {ZERO}\n", PARETO_HOOK_BYPASS="1")
    assert result.returncode == 0
    assert "WARNING" in result.stderr


def test_the_installer_points_the_clone_at_the_tracked_hooks(repo: pathlib.Path):
    hooks_dir = repo / ".githooks"
    hooks_dir.mkdir()
    (hooks_dir / "pre-push").write_text(HOOK.read_text())
    result = subprocess.run(
        ["bash", str(INSTALLER)], cwd=repo, capture_output=True, text=True, check=False,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "HOME": str(repo)},
    )
    assert result.returncode == 0, result.stderr
    assert _git(repo, "config", "--get", "core.hooksPath").strip() == ".githooks"


def test_the_hook_and_installer_are_executable_in_the_repository():
    assert HOOK.stat().st_mode & 0o111
    assert INSTALLER.stat().st_mode & 0o111


def test_fetch_tickets_passes_the_repo_through(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    import subprocess as sp

    from tools.check_commit_tickets import fetch_tickets

    seen: dict[str, object] = {}

    def _fake(*args, **kwargs):
        seen.update(kwargs)
        return sp.CompletedProcess(args=[], returncode=0, stdout='{"state": "OPEN"}', stderr="")

    monkeypatch.setattr(sp, "run", _fake)
    assert fetch_tickets({33}, cwd=tmp_path)[33].state == "OPEN"
    assert seen["cwd"] == str(tmp_path)


def test_fetch_tickets_handles_gh_being_absent(monkeypatch: pytest.MonkeyPatch):
    import subprocess as sp

    from tools.check_commit_tickets import fetch_tickets

    def _boom(*args, **kwargs):
        raise FileNotFoundError("gh: not found")

    monkeypatch.setattr(sp, "run", _boom)
    states = fetch_tickets({33})
    assert states[33].state == "UNKNOWN"
    assert "could not run gh" in states[33].detail


def test_a_lookup_failure_is_reported_as_a_lookup_failure(tmp_path: pathlib.Path):
    """A 403 from a workflow token without ``issues: read`` is not "this ticket does not exist".

    This exact confusion happened in the first CI run of the guard: the job failed with
    ``unknown_ticket #33 does not exist`` while the ticket was open — the token simply could not read it.
    """
    from tools.check_commit_tickets import TicketState

    commit = Commit(sha="a" * 40, subject="feat: x", body="Refs: #33", parents=("b" * 40,))
    report = check_commits(
        [commit],
        tickets={33: TicketState("UNKNOWN", "could not read #33: HTTP 403 (grant `issues: read`)")},
    )
    assert [v.reason for v in report.violations] == ["unknown_ticket"]
    assert "issues: read" in report.violations[0].detail


def test_fetch_tickets_reports_a_403_as_a_permission_problem(monkeypatch: pytest.MonkeyPatch):
    """The failure that actually happened in CI: the token could not read the issue."""
    import subprocess as sp

    from tools.check_commit_tickets import fetch_tickets

    def _fake(*args, **kwargs):
        return sp.CompletedProcess(
            args=[], returncode=1, stdout="", stderr="gh: HTTP 403: Resource not accessible"
        )

    monkeypatch.setattr(sp, "run", _fake)
    states = fetch_tickets({33})
    assert states[33].state == "UNKNOWN"
    assert "issues: read" in states[33].detail


def test_a_ticket_missing_from_the_supplied_file_is_named(
    repo: pathlib.Path, tmp_path: pathlib.Path, capsys
):
    """Drives ``main()`` rather than rebuilding its dict: the real path is what has to be covered."""
    _commit(repo, "feat: x\n\nRefs: #7")
    tickets = _tickets(tmp_path, {1: "OPEN"})
    code = main(
        ["--base", "HEAD~1", "--head", "HEAD", "--tickets", str(tickets), "--repo", str(repo)]
    )
    assert code == 1
    assert "is not in" in capsys.readouterr().out


# --- the structural half of "main only accepts PR merges" ------------------------------------


def test_a_direct_commit_is_not_a_merge(repo: pathlib.Path):
    """The rule the CI guard applies on `main`, testable without a GitHub event."""
    from tools.check_commit_tickets import is_merge_commit

    assert is_merge_commit(_git(repo, "rev-parse", "HEAD").strip(), cwd=repo) is False


def test_a_pr_style_merge_is_a_merge(repo: pathlib.Path):
    from tools.check_commit_tickets import is_merge_commit

    _git(repo, "checkout", "-q", "-b", "feature")
    _commit(repo, "feat: work\n\nRefs: #33", filename="feature.txt")
    _git(repo, "checkout", "-q", "main")
    _commit(repo, "docs: sibling\n\nRefs: #33", filename="readme.md")
    _git(repo, "merge", "--no-ff", "-m", "Merge branch 'feature'", "feature")
    assert is_merge_commit(_git(repo, "rev-parse", "HEAD").strip(), cwd=repo) is True


def test_require_merge_exits_one_for_a_direct_commit(repo: pathlib.Path, capsys):
    sha = _git(repo, "rev-parse", "HEAD").strip()
    assert main(["--require-merge", sha, "--repo", str(repo)]) == 1
    assert "not a merge commit" in capsys.readouterr().err


def test_require_merge_exits_zero_for_a_merge(repo: pathlib.Path):
    _git(repo, "checkout", "-q", "-b", "feature")
    _commit(repo, "feat: work\n\nRefs: #33", filename="feature.txt")
    _git(repo, "checkout", "-q", "main")
    _commit(repo, "docs: sibling\n\nRefs: #33", filename="readme.md")
    _git(repo, "merge", "--no-ff", "-m", "Merge branch 'feature'", "feature")
    sha = _git(repo, "rev-parse", "HEAD").strip()
    assert main(["--require-merge", sha, "--repo", str(repo)]) == 0


# --- audit mode: a merged range necessarily names tickets that have since closed ----------------


def test_a_closed_ticket_is_refused_by_default(repo: pathlib.Path, tmp_path: pathlib.Path, capsys):
    _commit(repo, "feat: closes it\n\nRefs: #31")
    tickets = _tickets(tmp_path, {31: "CLOSED"})
    code = main(["--base", "HEAD~1", "--head", "HEAD", "--tickets", str(tickets), "--repo", str(repo)])
    assert code == 1
    assert "closed_ticket" in capsys.readouterr().out


def test_allow_closed_tolerates_it_and_says_so(repo: pathlib.Path, tmp_path: pathlib.Path, capsys):
    """Auditing merged history: the commit that closed #31 is the reason #31 is closed."""
    _commit(repo, "feat: closes it\n\nRefs: #31")
    tickets = _tickets(tmp_path, {31: "CLOSED"})
    code = main(
        ["--base", "HEAD~1", "--head", "HEAD", "--tickets", str(tickets), "--repo", str(repo),
         "--allow-closed"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "tolerated" in out


def test_allow_closed_still_refuses_an_unknown_ticket(repo: pathlib.Path, tmp_path: pathlib.Path):
    """The flag excuses closure, not fabrication."""
    _commit(repo, "feat: x\n\nRefs: #9999")
    tickets = _tickets(tmp_path, {1: "OPEN"})
    code = main(
        ["--base", "HEAD~1", "--head", "HEAD", "--tickets", str(tickets), "--repo", str(repo),
         "--allow-closed"]
    )
    assert code == 1


def test_allow_closed_is_reported_in_json(repo: pathlib.Path, tmp_path: pathlib.Path, capsys):
    _commit(repo, "feat: closes it\n\nRefs: #31")
    tickets = _tickets(tmp_path, {31: "CLOSED"})
    code = main(
        ["--base", "HEAD~1", "--head", "HEAD", "--tickets", str(tickets), "--repo", str(repo),
         "--allow-closed", "--json"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["tolerated_closures"][0]["reason"] == "closed_ticket"
