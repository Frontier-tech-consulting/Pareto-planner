"""Abstract base classes for deployment specifications and orchestrator adapters (SOLID OCP/DIP).

Provides a single inheritance hierarchy so Qovery, AWS EKS, GCP GKE, and On-Premise adapters
share the same typed specification base (:class:`BaseDeploymentSpec`) and execution interface
(:class:`BaseOrchestratorAdapter`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from paretoplanner.environments import EnvironmentMode, HybridEnvironment
from paretoplanner.runtime.kv_cache import HandoffBreakEven, KVPlan, Provenance


class BaseDeploymentSpec(BaseModel):
    """Common declarative contract shared by all orchestrator deployment specifications."""

    model_config = ConfigDict(frozen=True)

    project_name: str = Field(min_length=1)
    environment_name: str = Field(min_length=1)
    environment_mode: EnvironmentMode = EnvironmentMode.PRODUCTION
    cluster_name: str = Field(min_length=1)
    byok_required: bool = False
    warnings: tuple[str, ...] = ()
    provenance: Provenance = "modelled"

    @property
    def is_production(self) -> bool:
        """Return ``True`` when the deployment targets ``EnvironmentMode.PRODUCTION``."""
        return self.environment_mode is EnvironmentMode.PRODUCTION

    @classmethod
    def spec_schema_version(cls) -> str:
        """Schema version identifier for serialized deployment specs."""
        return "0.2"


class BaseOrchestratorAdapter(ABC):
    """Abstract base class for cloud/on-premise orchestrator adapters (Qovery, AWS, GCP, On-Prem).

    Subclasses implement discovery (:meth:`list_organizations`, :meth:`list_ready_clusters`) and
    declarative projection (:meth:`render_spec`) behind one uniform interface.
    """

    provider_name: str = "generic"

    @abstractmethod
    def list_organizations(self) -> list[dict[str, Any]]:
        """Return accessible organizations/tenants for the configured credentials."""

    @abstractmethod
    def list_ready_clusters(self, organization_id: str) -> list[dict[str, Any]]:
        """Return healthy, deployable clusters for ``organization_id`` or fail closed."""

    @abstractmethod
    def render_spec(
        self,
        env: HybridEnvironment,
        *,
        kv_plan: KVPlan | None = None,
        handoff: HandoffBreakEven | None = None,
        model_id: str | None = None,
    ) -> BaseDeploymentSpec:
        """Project a validated :class:`HybridEnvironment` into a provider deployment spec."""


__all__ = [
    "BaseDeploymentSpec",
    "BaseOrchestratorAdapter",
]
