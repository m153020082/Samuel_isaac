
from .base.legged_robot import LeggedRobot
from .chiwuc2.chiwuc2_config import chiwuc2Cfg, chiwuc2CfgPPO
from .chiwuc2.chiwuc2_env import chiwuc2Env
from humanoid.utils.task_registry import task_registry

task_registry.register("chiwuc2", chiwuc2Env, chiwuc2Cfg(), chiwuc2CfgPPO() )
