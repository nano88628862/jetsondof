"""Opt-in, Z=50 mm direct-coordinate hover experiment. Production imports are unchanged."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import collision_guard as CG
import dofbot_kin as K
import run_command as RC
import homography_move as HM
import observe_poses as OP
import robot_executor as RX

MODEL = SimpleNamespace(LOOK=[90, 120, 0, 0, 90], MARGIN=3, GRIP_OPEN=30, GRIP_CLOSE=135,
                        WORKSPACE=dict(x=(0, 300), y=(-260, 260), z=(5, 300)))
DATA = json.loads((HERE / "tcp_hover_samples.json").read_text())
SAMPLES = {s["marker"]: s for s in DATA["samples"]}


def weights(x, y, vertices):
    (ax, ay), (bx, by), (cx, cy) = vertices
    den = (by-cy)*(ax-cx) + (cx-bx)*(ay-cy)
    u = ((by-cy)*(x-cx) + (cx-bx)*(y-cy)) / den
    v = ((cy-ay)*(x-cx) + (ax-cx)*(y-cy)) / den
    return u, v, 1-u-v


def correction(x, y, z, mode, axis="x"):
    if mode == "off":
        return 0.
    if z != DATA["z_mm"]:
        raise ValueError("Correction is only defined for Z=50 mm hover.")
    index = {"x":0, "z":2}[axis]
    triangles = DATA["triangles"] if axis == "x" else DATA["z_triangles"]
    for ids in triangles:
        tri = [SAMPLES[m] for m in ids]
        w = weights(x, y, [s["xyz"][:2] for s in tri])
        if min(w) >= -1e-9:
            d = -DATA["gain"] * sum(a*s["error"][index] for a,s in zip(w,tri))
            limit = DATA["max_correction_mm"]
            return min(limit, max(-limit, d))
    raise ValueError("Outside measured correction region. Use off to test the baseline.")


def fk(s):
    return [round(v, 3) for v in K.fk(K.servo_to_q(s[:5]))]


def plan(arm, goal, mode, axes="x"):
    if not all(map(math.isfinite, goal)) or goal[2] < 50:
        raise ValueError("Experiment requires finite XYZ and hover Z >= 50 mm.")
    if not all(lo <= v <= hi for v, (lo, hi) in zip(goal, (arm.WORKSPACE[k] for k in "xyz"))):
        raise ValueError("Nominal goal is outside the existing workspace.")
    dx = correction(*goal, mode, "x") if "x" in axes else 0.
    dz = correction(*goal, mode, "z") if "z" in axes else 0.
    effective = [goal[0]+dx, goal[1], goal[2]+dz]
    s = HM.tip_servo(arm, *effective)
    if s is None:
        raise ValueError("IK rejected the effective goal.")
    t = [int(round(v)) for v in s]
    return dict(mode=mode, goal_xyz=list(goal), effective_xyz=effective,
                axes=axes, correction_xyz=[dx,0,dz], command_s1_to_s5=t, command_fk=fk(t))


def check(start, target):
    ok, why = RX.path_ok(start, [("move", target)], [], guard=True)
    if ok:
        ok, why = RX.segment_ok(start, target, 20.)
    if not ok:
        raise ValueError("Path blocked: " + why)


def exclusive():
    pattern = r"(command_web|capture_web|pose_move|run_command|robot_executor|dofbot-near[^ ]*|dofbot-corners[^ ]*)\.py([[:space:]]|$)"
    r = subprocess.run(["pgrep", "-af", pattern], stdout=subprocess.PIPE)
    if r.returncode != 1:
        raise ValueError("Stop other arm controllers before this test.")


def read(reader):
    for _ in range(3):
        p = OP.read_pulses(reader.dev, range(1,7))
        if None not in p:
            a = [OP.pulse_to_angle(i,v) for i,v in enumerate(p,1)]
            if (0 <= a[5] <= 180 and all(lo-5 <= v <= hi+5
                for v,lo,hi in zip(a[:5],K.SERVO_MIN,K.SERVO_MAX))):
                return a
        time.sleep(.05)
    raise ValueError("Readback failed; no further motion.")



def grasp_path(arm, label, xy):
    if not all(map(math.isfinite, xy)):
        raise ValueError("Invalid cube or bottle center.")
    p = HM.params_for(label, RC.hm_args(False, False, .5))
    row = (None, label, p, *xy, {})
    k, why = RX.plan_motion(arm, row, [row], None)
    if k is None:
        raise ValueError(why)
    sim = RX.ArmProxy(arm, False, start=arm.LOOK)
    if not RX.seq_pick(sim, k) or not RX.go_look(sim, k):
        raise ValueError("Grasp IK failed.")
    prims = [(kind,[int(round(t)) for t in v] if kind=="move" else v) for kind,v in sim.prims]
    ok, why = RX.check_prims(arm.LOOK, prims)
    if ok:
        ok, why, _ = CG.check_collision(arm.LOOK, prims, [])
    if not ok:
        raise ValueError(why)
    return [v for kind,v in prims if kind=="move"][:3], p, k


def grasp_probe(a, arm, reader):
    poses,p,k = grasp_path(arm,a.label,a.xy)
    going = a.action=="grasp-check"
    start_expected = arm.LOOK if going else poses[-1]
    route = poses if going else list(reversed(poses[:-1]))+[arm.LOOK]
    floor = HM.TIP_Z_MIN - RX.GRASP_Z_SLACK

    def preflight():
        s = read(reader)
        if max(abs(u-v) for u,v in zip(s,start_expected))>3:
            raise ValueError("Start pose differs from expected pose.")
        if abs(s[5]-p["grip_open"])>3:
            raise ValueError("Gripper must already be at profile open angle.")
        return s

    start = preflight()
    print(json.dumps(dict(profile=a.label, planned_TCP=[k["tx"],k["ty"],k["tz"]], tcp_corr=k.get("tcp_corr"),
                          route=route, grip_remains_open=True), ensure_ascii=False))
    token = "GO "+a.action
    print("One test object only, clear path and hands/ruler out. Type "+token,flush=True)
    with open("/dev/tty") as tty:
        if tty.readline().strip()!=token:
            raise ValueError("Cancelled.")
    exclusive()
    start=preflight()
    for i,target in enumerate(route):
        if not RX.pose_in_limits(target)[0]:
            raise ValueError("Target outside servo range.")
        zmin = floor if (going and i==2) or (not going and i==0) else 20.
        ok, why = RX.segment_ok(start,target,zmin)
        if ok:
            ok,why,_ = CG.check_collision(start,[("move",target)],[])
        if not ok:
            raise ValueError(why)
        arm._last=start
        ms=max(3000,math.ceil(1000*max(abs(u-v) for u,v in zip(start,target))/arm.MAX_SPEED))
        arm.move_pose(target,ms)
        start=read(reader)
        print(json.dumps(dict(command=target,readback=start,readback_fk=fk(start))),flush=True)
        if max(abs(u-v) for u,v in zip(start,target))>3:
            raise ValueError("Tracking error >3 degrees. Stop at current pose.")
    print("Held; no closure or automatic follow-up.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action")
    for key in ("plan","move"):
        q=sub.add_parser(key)
        q.add_argument("xyz",nargs=3,type=float)
        q.add_argument("--mode",choices=("off","on"),default="off")
        q.add_argument("--axes",choices=("x","z","xz"),default="x")
    for key in ("grasp-plan","grasp-check","grasp-return"):
        q=sub.add_parser(key)
        q.add_argument("label",choices=("cube","Vita 500"))
        q.add_argument("xy",nargs=2,type=float)
        q.add_argument("--tcp",choices=("off","test"),default="off",
                       help="production tcp_correction: off = baseline, test = apply measured X/Z correction (grasp-return must match)")
        q.add_argument("--tcp-axes",choices=("x","z","xz"),default="xz",help="axes for --tcp test (grasp-return must match)")
    sub.add_parser("home")
    a=p.parse_args()
    if getattr(a,"tcp",None):
        import os
        os.environ["VLM_TCP_CORR"]="test" if a.tcp=="test" else "0"
        os.environ["VLM_TCP_AXES"]=a.tcp_axes
    if a.action is None:
        p.error("Choose plan, move, or home.")
    if a.action=="grasp-plan":
        poses,_,k=grasp_path(MODEL,a.label,a.xy)
        print(json.dumps(dict(moves=poses,target=[k["tx"],k["ty"],k["tz"]],tcp_corr=k.get("tcp_corr")),ensure_ascii=False))
        return
    if a.action=="plan":
        info=plan(MODEL,a.xyz,a.mode,a.axes)
        check(MODEL.LOOK,info["command_s1_to_s5"])
        print(json.dumps(dict(info,path_from_nominal_LOOK="pass")))
        return
    with open("/tmp/dofbot-corner-test.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        exclusive()
        import dofbot_arm as A
        reader=OP.Reader(True)
        if A._arm is None or reader.dev is None:
            raise ValueError("Servo driver unavailable.")
        if a.action in ("grasp-check","grasp-return"):
            grasp_probe(a,A,reader)
            return
        info=plan(A,a.xyz,a.mode,a.axes) if a.action=="move" else dict(command_s1_to_s5=A.LOOK)
        cmd=info["command_s1_to_s5"]

        def preflight():
            start=read(reader)
            if a.action=="move" and max(abs(u-v) for u,v in zip(start,A.LOOK))>3:
                raise ValueError("Start from LOOK for both A/B runs.")
            check(start,cmd)
            return start

        start=preflight()
        print(json.dumps(dict(info,start_readback=start,path="pass")),flush=True)
        token="GO "+a.action
        print("Empty path? Hands and ruler out? Type "+token,flush=True)
        with open("/dev/tty") as tty:
            if tty.readline().strip()!=token:
                raise SystemExit("Cancelled.")
        exclusive()
        start=preflight()
        command=cmd+[int(round(start[5]))]
        A._last=start
        ms=max(3000,math.ceil(1000*max(abs(u-v) for u,v in zip(start,cmd))/A.MAX_SPEED))
        A.move_pose(cmd,ms)
        time.sleep(1)
        actual=read(reader)
        print(json.dumps(dict(command=command,readback=actual,readback_fk=fk(actual))),flush=True)
        if max(abs(u-v) for u,v in zip(command,actual))>3:
            raise SystemExit("Tracking error >3 degrees; left at current pose.")
        print("Holding at target.")

if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        raise SystemExit(str(exc))
