"""外部配置边界校验（Pydantic v2）：启动期拦截字段拼错、类型错误与未知后端。

仅用于外部输入边界（config/*.yaml 与 --set 覆盖后）；核心运行态对象仍使用标准库 @dataclass。
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class BackendConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["openai_compat", "anthropic", "mock"]
    base_url: str | None = None
    model: str = ""
    api_key_env: str | None = None
    concurrency: int = Field(default=4, ge=1)
    retries: int = Field(default=3, ge=1)
    n_ctx_per_slot: int = Field(default=8192, ge=1024)
    cache_tag: str | None = None
    body: dict[str, Any] = Field(default_factory=dict)
    user_suffix: str = ""
    json_grammar: bool = True


class RolesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    context: str | None = None
    terms: str | None = None
    translate: str = "local"
    review: str | None = None
    edit: str | None = None
    judge: str | None = None


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    langs: list[Literal["en", "ja"]] = Field(default_factory=lambda: ["en", "ja"])
    chunk_lines: int = Field(default=40, ge=1)
    chunk_chars: int = Field(default=1800, ge=0)
    scene_concurrency: int = Field(default=8, ge=1)
    scene_brief: bool = True
    dedup_max_len: int = Field(default=12, ge=0)
    dedup_dialogue: bool = False
    review_mode: Literal["all", "off", "flagged"] | float | bool = "all"
    review_confirm_mistrans: bool = True
    edit_threshold: float = Field(default=5.0, ge=0)
    max_edit_rounds: int = Field(default=2, ge=0)
    verify_edits: bool = True
    retranslate_fallback: bool = True
    voice_transforms: bool = True
    rule_fix: bool = True
    prompt_glossary: bool = True
    prompt_personas: bool = True

    @field_validator("review_mode")
    @classmethod
    def _check_review_mode(cls, v):
        if isinstance(v, bool):  # YAML 1.1 把 off/on 解析成 bool
            return "all" if v else "off"
        if isinstance(v, (int, float)) and not (0.0 <= float(v) <= 1.0):
            raise ValueError("review_mode 抽样率必须在 [0, 1] 之间")
        return v


class TermsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    longtail_min_freq: int = Field(default=2, ge=1)
    resolve_longtail: bool = False
    llm_extract: bool = False
    translit_candidates: bool = True
    batch_size: int = Field(default=25, ge=1)


class KBConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exclude: list[str] = Field(default_factory=list)


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "Honkai: Star Rail"
    arc: str = "Amphoreus arc"
    setting_summary: str = "Greco-Roman flavored world with Titans, Chrysos Heirs, Coreflames"
    naming_style: str = (
        "Amphoreus names are Greek/Latin-flavored in English, "
        "katakana in Japanese for names; kanji for concepts where natural"
    )


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_policy: Literal["local_only", "allow_external"] = "local_only"
    cache_dir: str | None = ".cache/llm"
    backends: dict[str, BackendConfig]
    roles: RolesConfig
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    terms: TermsConfig = Field(default_factory=TermsConfig)
    kb: KBConfig = Field(default_factory=KBConfig)
    project: ProjectConfig = Field(default_factory=ProjectConfig)

    @model_validator(mode="after")
    def _check_role_backends(self) -> "AppConfig":
        for role in ("context", "terms", "translate", "review", "edit", "judge"):
            name = getattr(self.roles, role)
            if name is not None and name not in self.backends:
                raise ValueError(f"roles.{role} 引用了未定义的后端 {name!r}")
        return self


def validate_config(raw: dict) -> dict:
    """校验配置字典；通过后返回原 dict（并将 YAML 1.1 解析出的 review_mode 布尔值归一化）。"""
    parsed = AppConfig.model_validate(raw)
    if isinstance(raw.get("pipeline"), dict) and isinstance(raw["pipeline"].get("review_mode"), bool):
        raw["pipeline"]["review_mode"] = parsed.pipeline.review_mode
    return raw
