"""
BoosterK1.py : Booster K1 재생 (MuJoCo 뷰어). retarget.py가 변환 결과를 넘겨서 부른다.

  play_kinematic(mot) : 매 프레임 자세를 그대로 넣고 보여줌 (물리 없음, 반복 재생)
  play_physics(mot)   : 관절각을 목표로 PD 토크를 줘서 물리로 따라가게 함 (몸통은 공중에 고정)
  mot = {"q": (F, 22) 관절각, "root": (F, 7) 몸통 위치 + 쿼터니언(w, x, y, z), "fps": 초당 프레임, "names": 관절 이름}

K1 모델 메모
  - 관절 0자세 = T-pose, 액추에이터는 토크 타입 -> 물리 재생은 PD 제어로 토크 계산
  - XML 이름 != 공식 이름: elbow_pitch = Shoulder Yaw, elbow_yaw = Elbow
"""
import time
import numpy as np
import mujoco
import mujoco.viewer

from k1_model import XML, HAND_OFFSET

KP, KD = 100.0, 3.0                  # 물리 재생 PD 게인


# ---------------------------------------------------------------- 모델
def load(fixed_base: bool):
    """K1 모델 로드. fixed_base=True면 freejoint를 지워 몸통을 공중에 고정."""
    spec = mujoco.MjSpec.from_file(XML)
    if fixed_base:
        spec.delete(spec.joint("world_joint"))
    for side in ("left", "right"):
        spec.body(f"{side}_elbow_yaw_link").add_site(
            name=f"{side}_hand", pos=HAND_OFFSET[side], size=[0.02] * 3, rgba=[1, 0, 0, 1])
    spec.visual.scale.jointlength = 3.0   # 관절 축 화살표 길이
    spec.visual.scale.jointwidth = 0.3    # 관절 축 화살표 굵기
    m = spec.compile()
    return m, mujoco.MjData(m)


def hinge_joints(m):
    """몸통 freejoint를 제외한 관절 22개의 (이름, qpos 주소, 범위)."""
    out = []
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        out.append((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j),
                    m.jnt_qposadr[j], m.jnt_range[j].copy()))
    return out


# ---------------------------------------------------------------- 재생
def play_kinematic(mot):
    """매 프레임 qpos를 덮어쓰고 FK(mj_forward)만 계산. 물리 없음."""
    float_base = mot["root"] is not None
    m, d = load(fixed_base=not float_base)
    adr = [a for _, a, _ in hinge_joints(m)]
    dt = 1.0 / mot["fps"]
    with mujoco.viewer.launch_passive(m, d) as v:
        if float_base:                    # 몸통이 이동하면 카메라가 따라가게 (화면 밖으로 나가지 않도록)
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            v.cam.trackbodyid = 1         # 1 = trunk
            v.cam.distance = 3.0
        while v.is_running():
            t_start = time.time()
            for f in range(len(mot["q"])):
                if not v.is_running():
                    break
                if float_base:
                    d.qpos[0:7] = mot["root"][f]
                d.qpos[adr] = mot["q"][f]
                mujoco.mj_forward(m, d)
                v.sync()
                # 계산 시간과 상관없이 원래 속도를 유지 (벽시계 기준)
                time.sleep(max(0.0, t_start + (f + 1) * dt - time.time()))


def sample(q_frames, fps, t):
    """시간 t의 목표 관절각 (프레임 사이 선형 보간)."""
    x = t * fps
    i = int(np.floor(x))
    if i >= len(q_frames) - 1:
        return q_frames[-1]
    a = x - i
    return (1 - a) * q_frames[i] + a * q_frames[i + 1]


def play_physics(mot, kp=KP, kd=KD):
    """관절각을 목표로 PD 토크를 주고 mj_step으로 물리 진행. 몸통은 공중에 고정."""
    if mot["root"] is not None:
        print("[알림] 물리 재생은 몸통을 고정합니다 (균형 제어 없이 서 있으면 넘어짐)")
    m, d = load(fixed_base=True)          # 이 모델은 actuator i ↔ qpos i ↔ qvel i
    q_frames, fps = mot["q"], mot["fps"]
    duration = (len(q_frames) - 1) / fps

    def reset():
        mujoco.mj_resetData(m, d)
        d.qpos[:] = q_frames[0]           # 첫 프레임 자세에서 시작 (초기 튐 방지)
        mujoco.mj_forward(m, d)

    def step():
        q_des = sample(q_frames, fps, d.time)
        d.ctrl[:] = kp * (q_des - d.qpos) - kd * d.qvel
        mujoco.mj_step(m, d)
        return q_des

    reset()
    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running():
            if d.time >= duration:
                reset()
            t0 = time.time()
            for _ in range(int(1 / 60 / m.opt.timestep)):   # 60Hz 렌더, 1kHz 물리
                step()
            v.sync()
            time.sleep(max(0.0, 1 / 60 - (time.time() - t0)))