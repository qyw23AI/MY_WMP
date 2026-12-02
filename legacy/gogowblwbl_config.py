"""Mixed-terrain WMP task and model-specific AMP references for gogowblwbl."""

from .wblwbl_dog_v1.wblwbl_dog_v1_config import WblwblDogV1AMPCfg, WblwblDogV1AMPCfgPPO

MOTION_FILES = tuple(
    f"datasets/mocap_motions_gogowblwbl/{clip}.txt"
    for clip in ("trot1", "trot2", "hop1", "hop2")
)


class GogowblwblAMPCfg(WblwblDogV1AMPCfg):
    class init_state(WblwblDogV1AMPCfg.init_state):
        pos = [0.0, 0.0, 0.35]

    class asset(WblwblDogV1AMPCfg.asset):
        collapse_fixed_joints = False
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/gogowblwbl/urdf/gogowblwbl.urdf"

    class normalization(WblwblDogV1AMPCfg.normalization):
        base_height = 0.32

    class rewards(WblwblDogV1AMPCfg.rewards):
        base_height_target = 0.32

    class env(WblwblDogV1AMPCfg.env):
        amp_motion_files = MOTION_FILES


class GogowblwblAMPCfgPPO(WblwblDogV1AMPCfgPPO):
    class runner(WblwblDogV1AMPCfgPPO.runner):
        experiment_name = "gogowblwbl_amp"
        amp_motion_files = MOTION_FILES
