"""Helpers for the CalibAnything demo.

  make-config SRC_JSON OUT_DIR --seed S --rot-deg A --trans-m D
      Write OUT_DIR/calib.json: a copy of SRC_JSON whose initial extrinsic is the
      ground truth perturbed by a rotation of A degrees about a random axis and a
      translation of D metres in a random direction (right-multiplied, the same
      convention as the search in calibration.cpp). Data folders are symlinked.

  error SRC_JSON [EXTRINSIC_TXT]
      Print the error between the ground truth of SRC_JSON and the estimate in
      EXTRINSIC_TXT (as written by run_lidar2camera), or the initial guess of
      SRC_JSON when EXTRINSIC_TXT is omitted. Same convention as
      Calibrator::PrintCurrentError: E = T_gt * inv(T_est).
"""
import argparse
import json
import os
import re

import numpy as np


def load_json(path):
    with open(path) as f:
        return json.load(f)


def mat4(entry):
    return np.array(entry["data"], dtype=float).reshape(4, 4)


def rodrigues(axis, angle):
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def make_config(args):
    cfg = load_json(args.src)
    rng = np.random.default_rng(args.seed)
    gt = mat4(cfg["T_lidar_to_cam_gt"])
    delta = np.eye(4)
    delta[:3, :3] = rodrigues(rng.normal(size=3), np.deg2rad(args.rot_deg))
    t = rng.normal(size=3)
    delta[:3, 3] = args.trans_m * t / np.linalg.norm(t)
    init = gt @ delta
    cfg["T_lidar_to_cam"]["data"] = init.tolist()
    if args.threads > 0:
        cfg["params"]["thread"] = {"is_multi_thread": True, "num_thread": args.threads}
    os.makedirs(args.out, exist_ok=True)
    src_dir = os.path.dirname(os.path.abspath(args.src))
    for key in ("img_folder", "mask_folder", "pc_folder"):
        link = os.path.join(args.out, cfg[key])
        if not os.path.exists(link):
            os.symlink(os.path.join(src_dir, cfg[key]), link)
    with open(os.path.join(args.out, "calib.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print_error(gt, init, "init")


def read_extrinsic_txt(path):
    with open(path) as f:
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", f.read())
    return np.array([float(x) for x in nums[-16:]]).reshape(4, 4)


def print_error(gt, est, tag):
    err = gt @ np.linalg.inv(est)
    r = err[:3, :3]
    angle = np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0)))
    roll = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
    pitch = np.degrees(np.arcsin(np.clip(-r[2, 0], -1.0, 1.0)))
    yaw = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    rpy_norm = float(np.linalg.norm([roll, pitch, yaw]))
    t_norm = float(np.linalg.norm(err[:3, 3]))
    print("[err] %s rot_angle_deg=%.4f rpy_norm_deg=%.4f trans_m=%.4f rpy_deg=(%.3f %.3f %.3f) xyz_m=(%.4f %.4f %.4f)"
          % (tag, angle, rpy_norm, t_norm, roll, pitch, yaw, err[0, 3], err[1, 3], err[2, 3]))


def error(args):
    cfg = load_json(args.src)
    gt = mat4(cfg["T_lidar_to_cam_gt"])
    if args.extrinsic:
        print_error(gt, read_extrinsic_txt(args.extrinsic), args.tag)
    else:
        print_error(gt, mat4(cfg["T_lidar_to_cam"]), args.tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-config")
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rot-deg", type=float, default=3.0)
    p.add_argument("--trans-m", type=float, default=0.1)
    p.add_argument("--threads", type=int, default=0)
    p.set_defaults(func=make_config)
    p = sub.add_parser("error")
    p.add_argument("src")
    p.add_argument("extrinsic", nargs="?")
    p.add_argument("--tag", default="est")
    p.set_defaults(func=error)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
