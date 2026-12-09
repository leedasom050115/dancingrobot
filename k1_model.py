"""
k1_model.py : Booster K1 로봇 모델 — 관절각을 넣으면 각 부위 위치를 알려주는 도구 (K1 클래스).

K1 XML 이름 주의 : elbow_pitch = 실제로는 위팔 비틀기(어깨 yaw), elbow_yaw = 실제로는 팔꿈치 굽힘.
"""
import numpy as np
import mujoco

XML = "robots/K1/K1_22dof.xml"     # booster_assets 폴더에서 실행하는 것을 전제로 한 상대 경로
# 손 끝 위치 : K1에는 손 부품이 없어서 elbow_yaw_link 기준 20cm 떨어진 점 (왼팔 +y, 오른팔 -y)
HAND_OFFSET = {"left": [0.0, 0.2, 0.0], "right": [0.0, -0.2, 0.0]}
ELBOW_BACK_LIMIT = 0.05            # 팔꿈치를 뒤로 꺾을 수 있는 최대 각도 (rad). 사람처럼 앞으로만 굽게


def strip_aa(name):
    """XML은 일부 관절 이름 앞에 'aa'가 붙어 있음 (aaleft_shoulder_pitch_joint) -> 떼서 CSV 이름과 맞춤."""
    return name[2:] if name.startswith("aa") else name


class K1:
    """몸통을 공중에 고정한 K1. set()으로 관절각을 넣고 anchor()/point()로 위치를 읽는다.
    (몸통이 고정이라 몸통 기준 좌표 = 월드 좌표)"""

    def __init__(self, xml):
        spec = mujoco.MjSpec.from_file(xml)
        spec.delete(spec.joint("world_joint"))      # 몸통 freejoint 제거 -> 고정
        for side in ("left", "right"):
            spec.body(f"{side}_elbow_yaw_link").add_site(name=f"{side}_hand", pos=HAND_OFFSET[side])
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self._ids = {}                              # (종류, 이름) -> MuJoCo 번호

        self.names = []                             # 관절 이름 ('aa' 제거). 결과 배열의 열 순서
        self.adr, self.lo, self.hi = {}, {}, {}     # 이름 -> qpos 주소 / 최소 / 최대 각도
        for j in range(self.m.njnt):
            key = strip_aa(mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j))
            self.names.append(key)
            self.adr[key] = self.m.jnt_qposadr[j]
            self.lo[key], self.hi[key] = self.m.jnt_range[j]

        # 원래 범위대로면 "팔꿈치를 뒤로 꺾고 어깨를 크게 비틀어" 같은 방향을 만드는 답이 나와서 막는다
        # (왼팔은 -, 오른팔은 +가 굽힘)
        self.hi["left_elbow_yaw_joint"] = min(self.hi["left_elbow_yaw_joint"], ELBOW_BACK_LIMIT)
        self.lo["right_elbow_yaw_joint"] = max(self.lo["right_elbow_yaw_joint"], -ELBOW_BACK_LIMIT)

        mujoco.mj_kinematics(self.m, self.d)                         # T-pose 기준값들
        self.trunk_pos = self.d.xpos[self.bid("trunk")].copy()
        self.sole = self._sole_height()                              # 발목 관절 ~ 발바닥 높이
        self.leg = (np.linalg.norm(self.anchor("left_knee_pitch_joint") - self.anchor("left_hip_roll_joint"))
                    + np.linalg.norm(self.anchor("left_ankle_pitch_joint") - self.anchor("left_knee_pitch_joint")))
        self.arm = (np.linalg.norm(self.anchor("left_elbow_yaw_joint") - self.anchor("left_shoulder_roll_joint"))
                    + np.linalg.norm(self.point("left_hand") - self.anchor("left_elbow_yaw_joint")))
        self.sh_mid = (self.anchor("left_shoulder_roll_joint") + self.anchor("right_shoulder_roll_joint")) / 2

    def bid(self, name):
        if ("body", name) not in self._ids:     # 이름 -> 번호 찾기는 최적화 중 수십만 번 불려서 한 번 찾은 값은 저장
            self._ids["body", name] = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
        return self._ids["body", name]

    def jid(self, key):
        if ("joint", key) not in self._ids:
            for cand in (key, "aa" + key):
                j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, cand)
                if j >= 0:
                    self._ids["joint", key] = j
                    break
            else:
                raise KeyError(key)
        return self._ids["joint", key]

    def anchor(self, key):
        """관절의 현재 위치. set() 뒤에 불러야 바뀐 자세가 반영된다."""
        return self.d.xanchor[self.jid(key)]

    def point(self, name):
        """'left_hand' / 'right_hand'는 손 끝 site, 그 외는 관절 위치."""
        if name.endswith("_hand"):
            if ("site", name) not in self._ids:
                self._ids["site", name] = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, name)
            return self.d.site_xpos[self._ids["site", name]]
        return self.anchor(name)

    def sole_axes(self, side):
        """발(ankle_roll_link)의 방향 3x3 (몸통 기준). 열 0 = 발끝 방향, 열 2 = 발바닥 법선."""
        return self.d.xmat[self.bid(f"{side}_ankle_roll_link")].reshape(3, 3)

    def set(self, q):
        """{관절 이름: 각도(rad)}를 넣고 정기구학으로 모든 부품 위치를 다시 계산. 일부 관절만 넣어도 된다."""
        for k, v in q.items():
            self.d.qpos[self.adr[k]] = v
        mujoco.mj_kinematics(self.m, self.d)

    def _sole_height(self):
        """왼발 부품(메시 + 박스)의 가장 낮은 점까지의 높이. 박스를 감싸는 구로 근사하면 8cm 떠서 꼭짓점으로 잰다."""
        b = self.bid("left_ankle_roll_link")
        zmin = np.inf
        for g in range(self.m.ngeom):
            if self.m.geom_bodyid[g] != b:
                continue
            R = self.d.geom_xmat[g].reshape(3, 3)
            if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.m.geom_dataid[g]
                s, n = self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid]
                v = self.m.mesh_vert[s:s + n] @ R.T + self.d.geom_xpos[g]
            elif self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
                v = (signs * self.m.geom_size[g]) @ R.T + self.d.geom_xpos[g]
            else:
                v = (self.d.geom_xpos[g] - [0, 0, self.m.geom_rbound[g]])[None]
            zmin = min(zmin, v[:, 2].min())
        return self.anchor("left_ankle_pitch_joint")[2] - zmin