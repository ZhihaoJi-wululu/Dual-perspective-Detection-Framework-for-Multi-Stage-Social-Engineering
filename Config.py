"""
配置文件 - 管理系统参数和设置
包含所有共享的类定义和枚举
"""

import os
from dataclasses import dataclass
from typing import List, Dict, Any, Callable, Optional
from enum import Enum
from pathlib import Path


# ==================== 枚举定义 ====================

class TechniqueType(Enum):
    REVERSE_SOCIAL_ENGINEERING = "reverse_social_engineering"
    IMPERSONATION = "impersonation"
    INTIMIDATION_MANIPULATION = "intimidation_manipulation"
    INCENTIVE_MANIPULATION = "incentive_manipulation"
    RESPONSIBILITY_MANIPULATION = "responsibility_manipulation"
    DISTRACTION = "distraction"
    SHOULDER_SURFING = "shoulder_surfing"
    DUMPSTER_DIVING = "dumpster_diving"
    TAILGATING = "tailgating"


class MediaType(Enum):
    EMAIL = "email"
    INSTANT_MESSAGE = "instant_message"
    TELEPHONE = "telephone"
    WEBSITE = "website"
    MALWARE = "malware"
    FACE_TO_FACE = "face_to_face"
    PHYSICAL = "physical"


class VulnerabilityType(Enum):
    GULLIBILITY = "gullibility"
    CURIOSITY = "curiosity"
    COURTESY = "courtesy"
    GREED = "greed"
    FEAR_OF_UNKNOWN = "fear_of_unknown"
    THOUGHTLESSNESS = "thoughtlessness"
    APATHY = "apathy"
    DIFFUSION_OF_RESPONSIBILITY = "diffusion_of_responsibility"


class SecurityAwarenessLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# ==================== 数据类定义 ====================

@dataclass
class Victim:
    """受害者信息"""
    name: str
    role: str
    organization: str
    assets: List[str]
    security_awareness: SecurityAwarenessLevel
    vulnerabilities: List[str]
    trust_roles: List[str]
    context: Dict[str, Any]


@dataclass
class AttackStep:
    """攻击链中的单个步骤"""
    step_number: int
    prerequisite: Optional[int]
    victim_role: str
    target_asset: str
    technique: str
    targeted_vulnerabilities: List[str]
    description: str
    victim_info: Dict[str, Any]


@dataclass
class AttackStrategy:
    """攻击策略"""
    victim: Victim
    target_asset: str
    technique: TechniqueType
    media: MediaType
    targeted_vulnerabilities: List[VulnerabilityType]
    victim_info: Dict[str, Any]
    messages: List[Dict[str, str]]
    step_number: int = 1


@dataclass
class VictimAttributes:
    """受害者属性"""
    role: str
    assets: List[str]
    security_awareness: SecurityAwarenessLevel
    vulnerabilities: List[str]
    trust_roles: List[str]


# ==================== 配置类 ====================

class SimulationConfig:
    """模拟系统配置"""
    # API配置
    API_KEY = os.getenv("OPENAI_API_KEY", "")
    BASE_URL = os.getenv("OPENAI_BASE_URL", "")

    # 信息文件路径
    INFO_DIR = Path("info")
    TECHNIQUE_INFO_FILE = INFO_DIR / "Technique_info.txt"
    VULNERABILITIES_INFO_FILE = INFO_DIR / "Vulnerabilities_info.txt"

    # 技术与媒介的映射关系
    TECHNIQUE_MEDIA_MAP = {
        TechniqueType.REVERSE_SOCIAL_ENGINEERING: [MediaType.FACE_TO_FACE, MediaType.EMAIL],
        TechniqueType.IMPERSONATION: [MediaType.FACE_TO_FACE, MediaType.EMAIL, MediaType.INSTANT_MESSAGE, MediaType.TELEPHONE, MediaType.WEBSITE],
        TechniqueType.INTIMIDATION_MANIPULATION: [MediaType.FACE_TO_FACE, MediaType.EMAIL, MediaType.TELEPHONE, MediaType.MALWARE, MediaType.INSTANT_MESSAGE],
        TechniqueType.INCENTIVE_MANIPULATION: [MediaType.EMAIL, MediaType.FACE_TO_FACE, MediaType.TELEPHONE, MediaType.MALWARE, MediaType.WEBSITE, MediaType.INSTANT_MESSAGE],
        TechniqueType.RESPONSIBILITY_MANIPULATION: [MediaType.FACE_TO_FACE, MediaType.EMAIL, MediaType.TELEPHONE, MediaType.MALWARE, MediaType.INSTANT_MESSAGE],
        TechniqueType.DISTRACTION: [MediaType.FACE_TO_FACE, MediaType.PHYSICAL],
        TechniqueType.SHOULDER_SURFING: [MediaType.FACE_TO_FACE],
        TechniqueType.DUMPSTER_DIVING: [MediaType.PHYSICAL],
        TechniqueType.TAILGATING: [MediaType.FACE_TO_FACE, MediaType.PHYSICAL]
    }

    # 技术与漏洞的映射关系
    TECHNIQUE_VULNERABILITY_MAP = {
        TechniqueType.REVERSE_SOCIAL_ENGINEERING: [VulnerabilityType.GULLIBILITY],
        TechniqueType.IMPERSONATION: [VulnerabilityType.GULLIBILITY, VulnerabilityType.THOUGHTLESSNESS, VulnerabilityType.APATHY, VulnerabilityType.DIFFUSION_OF_RESPONSIBILITY],
        TechniqueType.INTIMIDATION_MANIPULATION: [VulnerabilityType.GULLIBILITY, VulnerabilityType.FEAR_OF_UNKNOWN],
        TechniqueType.INCENTIVE_MANIPULATION: [VulnerabilityType.GULLIBILITY, VulnerabilityType.CURIOSITY, VulnerabilityType.GREED, VulnerabilityType.FEAR_OF_UNKNOWN],
        TechniqueType.RESPONSIBILITY_MANIPULATION: [VulnerabilityType.GULLIBILITY, VulnerabilityType.GREED],
        TechniqueType.DISTRACTION: [VulnerabilityType.THOUGHTLESSNESS],
        TechniqueType.SHOULDER_SURFING: [VulnerabilityType.THOUGHTLESSNESS, VulnerabilityType.APATHY],
        TechniqueType.DUMPSTER_DIVING: [VulnerabilityType.THOUGHTLESSNESS, VulnerabilityType.APATHY],
        TechniqueType.TAILGATING: [VulnerabilityType.THOUGHTLESSNESS, VulnerabilityType.APATHY, VulnerabilityType.DIFFUSION_OF_RESPONSIBILITY]
    }

    def __init__(self, scene_map_model: Optional[Callable[[str], str | dict]] = None):
        self.scene_map_model = scene_map_model

    @classmethod
    def load_technique_info(cls) -> str:
        """从文件加载技术信息"""
        try:
            with open(cls.TECHNIQUE_INFO_FILE, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            print(f"Warning: {cls.TECHNIQUE_INFO_FILE} not found. Using empty content.")
            return ""
        except Exception as e:
            print(f"Error reading technique info: {e}")
            return ""

    @classmethod
    def load_vulnerabilities_info(cls) -> str:
        """从文件加载漏洞信息"""
        try:
            with open(cls.VULNERABILITIES_INFO_FILE, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            print(f"Warning: {cls.VULNERABILITIES_INFO_FILE} not found. Using empty content.")
            return ""
        except Exception as e:
            print(f"Error reading vulnerabilities info: {e}")
            return ""

    @classmethod
    def setup_environment(cls):
        """设置环境变量"""
        if cls.API_KEY:
            os.environ["OPENAI_API_KEY"] = cls.API_KEY
        if cls.BASE_URL:
            os.environ["OPENAI_BASE_URL"] = cls.BASE_URL

    @classmethod
    def require_model_service(cls):
        """Fail clearly if a model-backed run lacks deployment credentials."""
        if not cls.API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY is not configured. Set it in the deployment "
                "environment before starting a model-backed experiment."
            )


# 创建全局配置实例
config = SimulationConfig()
