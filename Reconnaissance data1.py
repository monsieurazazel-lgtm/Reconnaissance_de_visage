# -*- coding: utf-8 -*-
"""
Eigenfaces (PCA) sur AT&T/ORL (att_faces) + comparaison 2 méthodes :

SPLIT:
  - 8 images d'entraînement + 2 images de test par sujet (par défaut les 2 dernières images)

PCA:
  - même nombre de composantes K pour les 2 méthodes

MATCHING:
  (1) Baseline (comme ton ancien script avec whiten=True) :
      -> 1-NN avec distance L2 dans l'espace PCA "whitened" (z_i / sqrt(lambda_i))

  (2) Moon & Phillips (Perception 2001) Angle + Mahalanobis (Appendix A7) :
      -> 1-NN avec SIMILARITÉ = cos(angle) dans l'espace whitened

Option:
  - tester jusqu'à 2 images externes en mettant leurs chemins dans EXTERNAL_TEST_IMAGES
"""

import re
from pathlib import Path

import numpy as np
import cv2
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay


# ============================================================
# PARAMETRES (modifie ici)
# ============================================================

# DATA/att_faces doit être au même niveau que ce script
DATASET_ROOT = Path(__file__).resolve().parent / "DATA" / "att_faces"

# PCA
K_EIGENFACES = 80
SHOW_N_EIGENFACES = 16

# Split: 8 train + 2 test (par défaut les deux dernières images)
N_TRAIN_PER_SUBJECT = 8
# si tu veux explicitement quelles images sont test: positions dans la liste triée (ex: -2,-1)
TEST_POSITIONS = (-2, -1)

# Images test externes (jusqu'à 2) - mets None si tu n'en veux pas
# Exemples:
# EXTERNAL_TEST_IMAGES = [r"D:\...\test1.pgm", r"D:\...\test2.pgm"]
# EXTERNAL_TEST_IMAGES = ["test_images/test1.png", None]
EXTERNAL_TEST_IMAGES = [None, None]
TOPK_NEIGHBORS_TO_SHOW = 5


# ============================================================
# UTILS
# ============================================================
def natural_key(s: str):
    """Tri naturel: 2.pgm avant 10.pgm"""
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)]


def imread_unicode(path: Path, flags=cv2.IMREAD_GRAYSCALE):
    """
    Lecture robuste pour chemins Unicode sous Windows.
    Workaround: np.fromfile + cv2.imdecode.
    (imdecode lit depuis un buffer mémoire)
    """
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    return img


def show_image(vec, img_shape, title=""):
    plt.figure(figsize=(3.2, 3.2))
    plt.imshow(vec.reshape(img_shape), cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def show_eigenfaces(pca: PCA, img_shape, n_show=16):
    n_show = min(n_show, pca.components_.shape[0])
    cols = int(np.ceil(np.sqrt(n_show)))
    rows = int(np.ceil(n_show / cols))

    plt.figure(figsize=(10, 10))
    for i in range(n_show):
        ax = plt.subplot(rows, cols, i + 1)
        ax.imshow(pca.components_[i].reshape(img_shape), cmap="gray")
        ax.set_title(f"e{i+1}", fontsize=9)
        ax.axis("off")
    plt.suptitle("Top eigenfaces (PCA)")
    plt.tight_layout()
    plt.show()


def show_reconstructions(X, pca: PCA, img_shape, indices, title="Reconstructions"):
    n = len(indices)
    plt.figure(figsize=(3 * n, 6))
    for j, idx in enumerate(indices):
        x = X[idx:idx + 1]
        z = pca.transform(x)
        x_rec = pca.inverse_transform(z)

        ax1 = plt.subplot(2, n, j + 1)
        ax1.imshow(x.reshape(img_shape), cmap="gray")
        ax1.set_title("Original", fontsize=9)
        ax1.axis("off")

        ax2 = plt.subplot(2, n, n + j + 1)
        ax2.imshow(x_rec.reshape(img_shape), cmap="gray")
        ax2.set_title("Recon", fontsize=9)
        ax2.axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


# ============================================================
# DATA LOADING
# ============================================================
def load_att_faces(root_dir: Path):
    """
    Charge:
      root_dir/s1/*.pgm ...
    Retourne:
      X (n, d) float32 in [0,1]
      y (n,) int labels
      img_shape (h,w)
      paths (n,) list[Path]
      subject_to_indices: {sid: [indices de ses images dans l'ordre]}
    """
    root_dir = Path(root_dir)
    if not root_dir.exists():
        raise FileNotFoundError(f"Dataset introuvable:\n  {root_dir}")

    subject_dirs = sorted(
        [d for d in root_dir.iterdir() if d.is_dir() and d.name.lower().startswith("s")],
        key=lambda p: natural_key(p.name),
    )
    if len(subject_dirs) == 0:
        raise FileNotFoundError(f"Aucun dossier s1, s2, ... dans:\n  {root_dir}")

    subject_to_paths = {}
    for sd in subject_dirs:
        sid_str = re.sub(r"\D", "", sd.name)
        if sid_str == "":
            continue
        sid = int(sid_str)
        imgs = sorted(list(sd.glob("*.pgm")), key=lambda p: natural_key(p.name))
        if imgs:
            subject_to_paths[sid] = imgs

    if len(subject_to_paths) == 0:
        raise FileNotFoundError(f"Aucune image *.pgm trouvée sous:\n  {root_dir}")

    first_path = next(iter(subject_to_paths.values()))[0]
    first_img = imread_unicode(first_path, cv2.IMREAD_GRAYSCALE)
    if first_img is None:
        raise RuntimeError(f"Impossible de lire la première image:\n  {first_path}")

    img_shape = first_img.shape
    h, w = img_shape

    paths = []
    labels = []
    subject_to_indices = {}

    for sid in sorted(subject_to_paths.keys()):
        subject_to_indices[sid] = []
        for p in subject_to_paths[sid]:
            subject_to_indices[sid].append(len(paths))
            paths.append(p)
            labels.append(sid)

    X = np.zeros((len(paths), h * w), dtype=np.float32)
    for i, p in enumerate(paths):
        img = imread_unicode(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Impossible de lire l'image:\n  {p}")
        if img.shape != img_shape:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        X[i] = (img.astype(np.float32) / 255.0).ravel()

    y = np.array(labels, dtype=np.int32)
    return X, y, img_shape, paths, subject_to_indices


def split_8train_2test(subject_to_indices, n_train=8, test_positions=(-2, -1)):
    """
    Pour chaque sujet:
      - test = images aux positions test_positions (ex: -2 et -1)
      - train = toutes les autres
    (si jamais il y a plus/moins d'images, on s'adapte)
    """
    train_idx, test_idx = [], []

    for sid, idx_list in subject_to_indices.items():
        m = len(idx_list)
        if m < 3:
            # trop petit, on skip
            continue

        # Construire les indices test via positions
        tset = set()
        for pos in test_positions:
            # pos négatif ok
            if -m <= pos < m:
                tset.add(idx_list[pos])

        # Si pas assez de tests (cas rare), on complète avec la fin
        while len(tset) < max(1, m - n_train):
            tset.add(idx_list[-(len(tset) + 1)])

        # Train = le reste, et si trop grand, on prend les premiers n_train
        train_candidates = [i for i in idx_list if i not in tset]
        if len(train_candidates) > n_train:
            train_candidates = train_candidates[:n_train]

        # Test = le reste (les 2 qu’on veut)
        test_list = [i for i in idx_list if i in tset]

        train_idx.extend(train_candidates)
        test_idx.extend(test_list)

    return np.array(train_idx, dtype=int), np.array(test_idx, dtype=int)


def load_and_vectorize_image(path: Path, img_shape):
    """
    Lit une image (pgm/png/jpg...), grayscale, resize, normalize [0,1], vectorise (1,d).
    """
    img = imread_unicode(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Impossible de lire l'image:\n  {path}")

    h, w = img_shape
    if img.shape != (h, w):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    x = (img.astype(np.float32) / 255.0).ravel()[None, :]
    return x, img


# ============================================================
# DISTANCES / MATCHING
# ============================================================
def nn_predict_l2(X_train, y_train, X_test):
    """
    1-NN distance euclidienne (L2)
    Retourne y_pred, nn_index, nn_dist
    """
    A = X_test.astype(np.float32)
    B = X_train.astype(np.float32)

    A2 = np.sum(A * A, axis=1, keepdims=True)          # (n_test,1)
    B2 = np.sum(B * B, axis=1, keepdims=True).T        # (1,n_train)
    D2 = A2 + B2 - 2.0 * (A @ B.T)
    D2 = np.maximum(D2, 0.0)

    nn_index = np.argmin(D2, axis=1)
    nn_dist = np.sqrt(D2[np.arange(D2.shape[0]), nn_index])
    y_pred = y_train[nn_index]
    return y_pred, nn_index, nn_dist


def cosine_similarity_matrix(A, B, eps=1e-12):
    """
    Cosine similarity entre lignes de A (n_test,d) et B (n_train,d)
    """
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    num = A @ B.T
    An = np.linalg.norm(A, axis=1, keepdims=True)
    Bn = np.linalg.norm(B, axis=1, keepdims=True).T
    denom = np.maximum(An * Bn, eps)
    return num / denom


def nn_predict_angle(X_train, y_train, X_test):
    """
    1-NN par angle: on maximise cos(angle) (cosine similarity)
    Retourne y_pred, nn_index, nn_sim
    """
    sims = cosine_similarity_matrix(X_test, X_train)
    nn_index = np.argmax(sims, axis=1)
    nn_sim = sims[np.arange(sims.shape[0]), nn_index]
    y_pred = y_train[nn_index]
    return y_pred, nn_index, nn_sim


def topk_neighbors_l2(x, X_train, y_train, train_paths, k=5):
    D2 = np.sum((X_train - x) ** 2, axis=1)
    idx = np.argsort(D2)[:k]
    return [(int(y_train[i]), float(np.sqrt(D2[i])), train_paths[i]) for i in idx]


def topk_neighbors_angle(x, X_train, y_train, train_paths, k=5):
    sims = cosine_similarity_matrix(x, X_train)[0]
    idx = np.argsort(-sims)[:k]
    return [(int(y_train[i]), float(sims[i]), train_paths[i]) for i in idx]


# ============================================================
# MAIN
# ============================================================
def main():
    print("Dataset root:", DATASET_ROOT)
    print("Exists:", DATASET_ROOT.exists())

    # 1) Load
    X, y, img_shape, paths, subject_to_indices = load_att_faces(DATASET_ROOT)
    print(f"Loaded: {len(X)} images | {len(subject_to_indices)} sujets | img={img_shape}")

    # 2) Split 8 train + 2 test
    tr_idx, te_idx = split_8train_2test(
        subject_to_indices,
        n_train=N_TRAIN_PER_SUBJECT,
        test_positions=TEST_POSITIONS
    )

    X_train, y_train = X[tr_idx], y[tr_idx]
    X_test, y_test = X[te_idx], y[te_idx]
    print(f"Train: {len(X_train)} | Test: {len(X_test)} (≈2 tests / sujet)")

    # 3) PCA (whiten=False ici, on contrôle nous-mêmes le whitening avec lambda)
    pca = PCA(n_components=K_EIGENFACES, svd_solver="randomized", whiten=False, random_state=0)
    Z_train = pca.fit_transform(X_train)
    Z_test = pca.transform(X_test)

    explained = 100.0 * float(np.sum(pca.explained_variance_ratio_))
    print(f"PCA: K={K_EIGENFACES} | variance expliquée cumulée ≈ {explained:.1f}%")

    # 4) Whitening "Mahalanobis" : z_i / sqrt(lambda_i)
    lam = pca.explained_variance_.astype(np.float32)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(lam, 1e-12))

    Z_train_w = Z_train * inv_sqrt[None, :]
    Z_test_w = Z_test * inv_sqrt[None, :]

    # ========================================================
    # METHOD 1 (Baseline comme avant): L2 sur WHITENED PCA
    # ========================================================
    y_pred_l2w, nn_idx_l2w, nn_dist_l2w = nn_predict_l2(Z_train_w, y_train, Z_test_w)
    acc_l2w = accuracy_score(y_test, y_pred_l2w)

    print("\n==================== METHOD 1: L2 sur PCA WHITENED ====================")
    print(f"Accuracy: {acc_l2w*100:.2f}%")
    print(classification_report(y_test, y_pred_l2w, zero_division=0))

    # ========================================================
    # METHOD 2 (Moon & Phillips A7): Angle + Mahalanobis
    # => cosine similarity sur PCA WHITENED
    # ========================================================
    y_pred_ang, nn_idx_ang, nn_sim_ang = nn_predict_angle(Z_train_w, y_train, Z_test_w)
    acc_ang = accuracy_score(y_test, y_pred_ang)

    print("\n================ METHOD 2: Angle + Mahalanobis (cosine sur whitened) ================")
    print(f"Accuracy: {acc_ang*100:.2f}%")
    print(classification_report(y_test, y_pred_ang, zero_division=0))

    # Comparaison
    print("\n==================== COMPARAISON ====================")
    print(f"L2 (whitened PCA) accuracy      : {acc_l2w*100:.2f}%")
    print(f"Angle+Mahalanobis accuracy      : {acc_ang*100:.2f}%")
    print(f"Delta (Angle+Mah - L2whiten)    : {(acc_ang - acc_l2w)*100:+.2f} points")

    # 5) Figures
    mean_face = np.mean(X_train, axis=0)
    show_image(mean_face, img_shape, "Visage moyen (train)")
    show_eigenfaces(pca, img_shape, n_show=SHOW_N_EIGENFACES)

    disp1 = ConfusionMatrixDisplay.from_predictions(y_test, y_pred_l2w, xticks_rotation=90)
    disp1.ax_.set_title("Confusion matrix - L2 (whitened PCA)")
    plt.tight_layout()
    plt.show()

    disp2 = ConfusionMatrixDisplay.from_predictions(y_test, y_pred_ang, xticks_rotation=90)
    disp2.ax_.set_title("Confusion matrix - Angle+Mahalanobis (cosine on whitened)")
    plt.tight_layout()
    plt.show()

    show_reconstructions(X, pca, img_shape, te_idx[:3].tolist(), title=f"Reconstructions (K={K_EIGENFACES})")

    # 6) Test jusqu'à 2 images externes
    train_paths = [paths[i] for i in tr_idx]

    for j, test_img in enumerate(EXTERNAL_TEST_IMAGES, start=1):
        if test_img in (None, "", "None"):
            continue

        test_path = Path(test_img)
        if not test_path.is_absolute():
            test_path = (Path(__file__).resolve().parent / test_path).resolve()

        x_vec, img_gray = load_and_vectorize_image(test_path, img_shape)
        z = pca.transform(x_vec)
        z_w = z * inv_sqrt[None, :]

        top_l2 = topk_neighbors_l2(z_w, Z_train_w, y_train, train_paths, k=TOPK_NEIGHBORS_TO_SHOW)
        pred_l2 = top_l2[0][0]

        top_ang = topk_neighbors_angle(z_w, Z_train_w, y_train, train_paths, k=TOPK_NEIGHBORS_TO_SHOW)
        pred_ang = top_ang[0][0]

        print(f"\n==================== TEST IMAGE EXTERNE #{j} ====================")
        print("Image:", test_path)
        print(f"[L2 whitened]   prediction: s{pred_l2}")
        print(f"[Angle+Mah]     prediction: s{pred_ang}")

        print(f"\nTop-{TOPK_NEIGHBORS_TO_SHOW} voisins L2 (distance plus petite = mieux):")
        for r, (sid, dist, pth) in enumerate(top_l2, 1):
            print(f"  #{r}: s{sid} | dist={dist:.4f} | {pth}")

        print(f"\nTop-{TOPK_NEIGHBORS_TO_SHOW} voisins Angle+Mah (sim plus grande = mieux):")
        for r, (sid, sim, pth) in enumerate(top_ang, 1):
            print(f"  #{r}: s{sid} | sim={sim:.4f} | {pth}")

        # Affichage test + meilleurs matches
        best_l2_path = top_l2[0][2]
        best_ang_path = top_ang[0][2]
        best_l2_img = imread_unicode(best_l2_path, cv2.IMREAD_GRAYSCALE)
        best_ang_img = imread_unicode(best_ang_path, cv2.IMREAD_GRAYSCALE)

        plt.figure(figsize=(12, 3.8))
        ax1 = plt.subplot(1, 3, 1)
        ax1.imshow(img_gray, cmap="gray")
        ax1.set_title("Test image")
        ax1.axis("off")

        ax2 = plt.subplot(1, 3, 2)
        ax2.imshow(best_l2_img, cmap="gray")
        ax2.set_title(f"Best L2 whitened: s{pred_l2}\n{best_l2_path.name}")
        ax2.axis("off")

        ax3 = plt.subplot(1, 3, 3)
        ax3.imshow(best_ang_img, cmap="gray")
        ax3.set_title(f"Best Angle+Mah: s{pred_ang}\n{best_ang_path.name}")
        ax3.axis("off")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
