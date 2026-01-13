import numpy as np
import math as ma
import csv


###code by chat-gpt###############

def rotation_matrix_from_vectors(a, b):
    """
    回傳旋轉矩陣，把向量 a 旋轉到向量 b
    a, b: 3D 向量 (numpy array)
    """
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = np.dot(a, b)
    #if np.allclose(c, 1, rtol=1e-10):  # 已經平行同方向
    #    return np.eye(3)
    #if np.allclose(c, -1):  # 反方向
        # 找一個與 a 不平行的向量來構造旋轉
    #    perp = np.array([1, 0, 0]) if not np.allclose(a, [1,0,0]) else np.array([0,1,0])
    #    v = np.cross(a, perp)
    #    v /= np.linalg.norm(v)
    #    H = np.eye(3) - 2 * np.outer(v, v)
    #    return H
    s = np.linalg.norm(v)
    kmat = np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])
    R = np.eye(3) + kmat + kmat @ kmat * ((1 - c) / (s**2))
    return R

def parse_structure(lines):
    atoms = []
    coords = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 4:
            atoms.append(parts[0])
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(atoms), np.array(coords)

def format_structure(atoms, coords):
    lines = []
    for atom, (x, y, z) in zip(atoms, coords):
        lines.append(f"{atom:<2s} {x:15.9f} {y:15.9f} {z:15.9f}")
    return "\n".join(lines)


def format_structure(atoms, coords):
    lines = []
    for atom, (x, y, z) in zip(atoms, coords):
        lines.append(f"{atom:<2s} {x:15.9f} {y:15.9f} {z:15.9f}")
    return "\n".join(lines)

def save_structure(filename, atoms, coords):
    natm = len(atoms)
    natm = str(natm)
    text = format_structure(atoms, coords)
    with open(filename, "w") as f:
        f.write(natm + "\n")
        f.write("Model[1]: Jmol 16.2.21  2024-07-26 08:09\n")
        f.write(text + "\n")
    print(f"saved to {filename}")