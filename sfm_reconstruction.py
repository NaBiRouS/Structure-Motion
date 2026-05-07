import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import least_squares
import os



def load_and_preprocess_images(folder_path, shrink):
    image_files = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
    ])

    if len(image_files) < 2:
        raise ValueError("folder has to contain at least 2 images")

    processed_images = []

    for img_file in image_files:
        img_path = os.path.join(folder_path, img_file)
        img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)

        if img is None:
            raise FileNotFoundError(f"Impossible to load image : {img_file}")

        # redimensionnement
        img = cv.resize(img, (0, 0), fx=shrink, fy=shrink, interpolation=cv.INTER_CUBIC)

        # reduction du bruit
        img = cv.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)

        # amelioration du contraste
        clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)

        processed_images.append(img)

    print(f"{len(processed_images)} images loaded and preprocessed\n")

    # VISUALISATION
    cols = 5
    rows = (len(processed_images) + cols - 1) // cols
    plt.figure(figsize=(3.5 * cols, 3.5 * rows))

    for i, img in enumerate(processed_images):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(img, cmap='gray')
        plt.title(f"Image {i+1}")
        plt.axis('off')

    plt.tight_layout()
    plt.show()
    
    return processed_images


def detect_sift_features(images):
    sift = cv.SIFT_create()

    keypoints_list = []
    descriptors_list = []

    for i, img in enumerate(images):
        kp, des = sift.detectAndCompute(img, None)
        keypoints_list.append(kp)
        descriptors_list.append(des)

        print(f"[Image {i+1}]: {len(kp)} keypoints found")

    # VISUALISATION
    cols = 5
    rows = (len(images) + cols - 1) // cols
    plt.figure(figsize=(3.5 * cols, 3.5 * rows))

    for i, (img, kp) in enumerate(zip(images, keypoints_list)):
        img_kp = cv.drawKeypoints(img, kp, None, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        plt.subplot(rows, cols, i + 1)
        plt.imshow(img_kp, cmap='gray')
        plt.title(f"Keypoints Image {i+1}")
        plt.axis('off')

    plt.tight_layout()
    plt.show()

    return keypoints_list, descriptors_list


def match_keypoints(images, keypoints_list, descriptors_list, ratio_thresh):
    index_params = dict(algorithm=1, trees=5)  # KDTree
    search_params = dict(checks=50)
    flann = cv.FlannBasedMatcher(index_params, search_params)

    all_good_matches = []

    for i in range(len(images) - 1):
        des1 = descriptors_list[i]
        des2 = descriptors_list[i + 1]
        kp1 = keypoints_list[i]
        kp2 = keypoints_list[i + 1]
        img1 = images[i]
        img2 = images[i + 1]

        matches = flann.knnMatch(des1, des2, k=2)

        good_matches = []
        for m, n in matches:
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

        all_good_matches.append(good_matches)
        print(f"[Image {i+1} <-> Image {i+2}]: {len(good_matches)} good matches")

        # VISUALISATION
        img_matches = cv.drawMatches(
            img1, kp1, img2, kp2, good_matches, None,
            flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        cv.imshow(f"Matches {i+1} <-> {i+2}", img_matches)
        cv.waitKey(0)
    cv.destroyAllWindows()

    return all_good_matches


def compute_essential_matrix(kp_list, matches_list, K):
    essential_matrices = []
    inlier_points = []

    for i in range(len(kp_list) - 1):
        kp1 = kp_list[i]
        kp2 = kp_list[i + 1]
        matches = matches_list[i]

        # extraire les points correspondants pour les 2 images de la paire
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

        # calcul de la matrice essentielle
        essential_matrix, mask = cv.findEssentialMat(
            pts1, pts2, K, method=cv.RANSAC, prob=0.999, threshold=0.4
        )
        essential_matrices.append(essential_matrix)

        # filter inliers
        pts1_inliers = pts1[mask.ravel() == 1]
        pts2_inliers = pts2[mask.ravel() == 1]
        inlier_points.append((pts1_inliers, pts2_inliers))

        # VISUALISATION
        print(f"Essential matrix between image {i+1} and image {i+2}:")
        print(essential_matrix)

        print(f"\nImage Pair {i+1} -> {i+2}:")
        print(f"  Inliers found after findEssentialMat: {len(pts1_inliers)}")
        print(f"  First 5 inlier correspondences (image{i+1} -> image{i+2}):")
        for p1, p2 in zip(pts1_inliers[:5], pts2_inliers[:5]):
            print(f"    pt1: {p1}, pt2: {p2}")
        print("\n")
    
    return essential_matrices, inlier_points


def recover_camera_poses(essential_matrices, inlier_points, K):
    poses = []

    for i, E in enumerate(essential_matrices):
        pts1, pts2 = inlier_points[i]

        # calcul de la pose a partir de la matrice essentielle
        _, R, t, _ = cv.recoverPose(E, pts1, pts2, K)
        poses.append((R, t))

        # VISUALISATION
        print(f"\nPose between image {i+1} and image {i+2}:")
        print("Rotation R:\n", R)
        print("Translation t:\n", t)

    return poses


def compute_and_show_disparity(img1, img2, idx1=1, idx2=2, min_disp=-64, num_disp=128, block_size=9):
    """
    Calcule et affiche la carte de disparité entre deux images rectifiées.
    """

    # Assurer la même taille
    if img1.shape != img2.shape:
        img2 = cv.resize(img2, (img1.shape[1], img1.shape[0]))

    # Convertir en CV_8U
    if img1.dtype != np.uint8:
        img1 = cv.normalize(img1, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

    if img2.dtype != np.uint8:
        img2 = cv.normalize(img2, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

    stereo = cv.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,  # divisible by 16
        blockSize=block_size,
        P1=8 * 3 * block_size ** 2,
        P2=32 * 3 * block_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2
    )

    disparity = stereo.compute(img1, img2).astype(np.float32) / 16.0

    plt.figure(figsize=(5, 5))
    plt.imshow(disparity, cmap='plasma')
    plt.colorbar()
    plt.title(f"Carte de Disparité — image {idx1} et image {idx2}")
    plt.axis("off")
    plt.show()


def triangulate_points_reference_based(inlier_points, poses, K):
    all_pts3d = []
    projection_matrices = []

    # premiere camera a l’origine
    R_total = np.eye(3)
    t_total = np.zeros((3,1))
    P0 = K @ np.hstack((R_total, t_total))
    projection_matrices.append(P0)
    print("Projection Matrix P1 (Camera 1):\n", P0, "\n")

    for idx, ((pts1, pts2), (R, t)) in enumerate(zip(inlier_points, poses)):
        # mettere a jour la translation et la rotation
        t_total = t_total + R_total @ t
        R_total = R @ R_total

        # construire la matrice P de la camera courrante
        P = K @ np.hstack((R_total, t_total))
        projection_matrices.append(P)
        print(f"\nProjection Matrix P{idx+2} (Camera {idx+2}):\n", P)

        # triangulate contre la premiere camera
        pts4d = cv.triangulatePoints(P0, P, pts1.T, pts2.T)
        pts3d = (pts4d[:3] / pts4d[3]).T  # (N, 3)
        all_pts3d.append(pts3d)
        print(f"Triangulated {pts3d.shape[0]} points between image 1 and {idx+2}")

    print(f"\nTotal number of 3D points: {len(all_pts3d)}")

    # return a flattened point cloud for visualisation
    flat_cloud = np.vstack(all_pts3d) if all_pts3d else np.zeros((0,3))

    return all_pts3d, projection_matrices, flat_cloud


def triangulate_points_sequential(inlier_points, poses, K):
    all_pts3d = []
    projection_matrices = []

    # premiere camera a l’origine
    R_prev = np.eye(3)
    t_prev = np.zeros((3, 1))
    P_prev = K @ np.hstack((R_prev, t_prev))
    projection_matrices.append(P_prev)
    print("Projection Matrix P1 (Camera 1):\n", P_prev, "\n")

    for idx, ((pts1, pts2), (R, t)) in enumerate(zip(inlier_points, poses)):
        # mettere a jour la translation et la rotation
        t_curr = t_prev + R_prev @ t
        R_curr = R @ R_prev

        # construire la matrice P de la camera courrante
        P_curr = K @ np.hstack((R_curr, t_curr))
        projection_matrices.append(P_curr)
        print(f"\nProjection Matrix P{idx+2} (Camera {idx+2}):\n", P_curr)


        # triangulation entre caméra précédente et courante
        pts4d = cv.triangulatePoints(P_prev, P_curr, pts1.T, pts2.T)
        pts3d = (pts4d[:3] / pts4d[3]).T  # (N, 3)
        all_pts3d.append(pts3d)
        print(f"Triangulated {pts3d.shape[0]} points between image {idx+1} and {idx+2}")

        # avancer pour la prochaine iteration
        R_prev, t_prev, P_prev = R_curr, t_curr, P_curr

    print(f"\nTotal number of 3D points: {len(all_pts3d)}")

    # empiler pour flat_cloud
    flat_cloud = np.vstack(all_pts3d) if all_pts3d else np.zeros((0, 3))

    return all_pts3d, projection_matrices, flat_cloud


def compute_reprojection_error_reference_based(inlier_points, all_pts3d, projection_matrices):
    errors = []
    P0 = projection_matrices[0]

    for i, ((pts1, pts2), pts3d) in enumerate(zip(inlier_points, all_pts3d), start=1):
        Pi = projection_matrices[i]

        # form homogeneous 3D
        X = np.hstack((pts3d, np.ones((pts3d.shape[0], 1)))).T  # (4, N)

        # reproject into image 0
        x0 = (P0 @ X)
        x0 = (x0[:2]/x0[2]).T  # convertir en cordonnees d'images (N, 2)

        # reproject into image i
        x1 = (Pi @ X)
        x1 = (x1[:2]/x1[2]).T

        # calculer la distance euclidean entre le point 2D (pts) et le point projetee (x)
        e0 = np.linalg.norm(pts1 - x0, axis=1)
        e1 = np.linalg.norm(pts2 - x1, axis=1)

        print(f"Pair 1-{i+1}: mean reprojection error img1= {e0.mean():.2f}px, img{i+1}= {e1.mean():.2f}px")

        errors.extend(e0.tolist())
        errors.extend(e1.tolist())

    errors = np.array(errors)
    print(f"\nOverall reprojection error stats:")
    print(f"  Min:  {errors.min():.2f}px")
    print(f"  Mean: {errors.mean():.2f}px")
    print(f"  Std:  {errors.std():.2f}px")
    print(f"  Max:  {errors.max():.2f}px")

    return errors


def compute_reprojection_error_sequential(inlier_points, all_pts3d, projection_matrices):
    errors = []

    for i, ((pts_prev, pts_curr), pts3d) in enumerate(zip(inlier_points, all_pts3d)):
        P_prev = projection_matrices[i]
        P_curr = projection_matrices[i+1]

        # build homogeneous 3D points
        X = np.vstack((pts3d.T, np.ones((1, pts3d.shape[0])))) # (4, N)

        # reproject into camera i
        x_prev_h = P_prev @ X
        x_prev = (x_prev_h[:2] / x_prev_h[2]).T  # (N, 2)

        # reproject into camera i+1
        x_curr_h = P_curr @ X
        x_curr = (x_curr_h[:2] / x_curr_h[2]).T

        # calculer la distance euclidean
        e_prev = np.linalg.norm(pts_prev - x_prev, axis=1)
        e_curr = np.linalg.norm(pts_curr - x_curr, axis=1)

        print(f"Pair {i+1}-{i+2}: mean reprojection error img{i+1}= {e_prev.mean():.2f}px, img{i+2}={e_curr.mean():.2f}px")

        errors.extend(e_prev.tolist())
        errors.extend(e_curr.tolist())

    errors = np.array(errors)
    print(f"\nOverall reprojection error stats:")
    print(f"  Min:  {errors.min():.2f}px")
    print(f"  Mean: {errors.mean():.2f}px")
    print(f"  Std:  {errors.std():.2f}px")
    print(f"  Max:  {errors.max():.2f}px")

    return errors


def visualize_point_cloud(point_cloud):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    xs, ys, zs = point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2]
    ax.scatter(xs, ys, zs, s=1, c='b')

    ax.set_title("3D Point Cloud")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    plt.show()


def visualize_point_cloud_with_cameras(point_cloud, poses):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')


    xs, ys, zs = point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2]
    sc = ax.scatter(
        xs, ys, zs,
        c=zs,
        cmap='viridis',
        s=1,
        alpha=0.6,
        marker='o'
    )

    cbar = fig.colorbar(sc, ax=ax, shrink=0.6)
    cbar.set_label('Depth (Z)')


    # plot camera centers
    R_total = np.eye(3)
    t_total = np.zeros((3, 1))
    cam_centers = [t_total.ravel()]

    for R, t in poses:
        t_total = t_total + R_total @ t
        R_total = R @ R_total
        cam_centers.append(t_total.ravel())

    cam_centers = np.array(cam_centers)
    ax.plot(
        cam_centers[:, 0], cam_centers[:, 1], cam_centers[:, 2],
        '-o', color='red', label='Camera path', markersize=4
    )

    # equal aspect ratio
    max_range = np.ptp(point_cloud, axis=0).max()
    mid_x = np.mean(point_cloud[:, 0])
    mid_y = np.mean(point_cloud[:, 1])
    mid_z = np.mean(point_cloud[:, 2])
    ax.set_xlim(mid_x - max_range/2, mid_x + max_range/2)
    ax.set_ylim(mid_y - max_range/2, mid_y + max_range/2)
    ax.set_zlim(mid_z - max_range/2, mid_z + max_range/2)

    
    ax.set_title("3D Point Cloud with Camera Path")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=30, azim=45)
    ax.legend()

    plt.tight_layout()
    plt.show()



def run_bundle_adjustment(all_pts3d, inlier_points, poses, K):
    """
    Run bundle adjustment on the SfM results.
    
    Args:
        all_pts3d: List of 3D triangulated points arrays from each pair
        inlier_points: List of tuples (pts1, pts2) with 2D matched points
        poses: List of tuples (R, t) where R is rotation matrix and t is translation vector
        K: Camera intrinsic matrix
    
    Returns:
        optimized_poses: Optimized camera poses as list of (R, t) tuples
        optimized_points: Optimized 3D points
        optimized_camera_params: Raw optimized camera parameters
    """
    from scipy.spatial.transform import Rotation
    
    # Convert poses to angle-axis representation
    camera_params = []
    
    # First camera is at the origin (identity rotation, zero translation)
    R_total = np.eye(3)
    t_total = np.zeros((3, 1))
    
    # Add the first camera (reference camera at origin)
    angle_axis_first = Rotation.from_matrix(R_total).as_rotvec()
    camera_params.append(np.concatenate([angle_axis_first, t_total.flatten()]))
    
    # Process subsequent cameras (cumulative transformations from your triangulation function)
    for R, t in poses:
        # Update position (same as in your triangulation function)
        t_total = t_total + R_total @ t
        R_total = R @ R_total
        
        # Convert rotation matrix to angle-axis representation
        angle_axis = Rotation.from_matrix(R_total).as_rotvec()
        
        # Combine into camera parameters [rx, ry, rz, tx, ty, tz]
        camera_params.append(np.concatenate([angle_axis, t_total.flatten()]))
    
    camera_params = np.array(camera_params)
    
    # Flatten all_pts3d into a single array for optimization
    points_3d = np.vstack(all_pts3d)
    
    # Prepare data for bundle adjustment
    points_2d = []
    camera_indices = []
    point_indices = []
    
    point_offset = 0
    
    # We need to set up the correspondences between 3D points and their 2D observations
    for cam_idx, (pts1, pts2) in enumerate(inlier_points):
        # Camera 1 (reference) observes pts1
        for i, pt in enumerate(pts1):
            points_2d.append(pt)
            camera_indices.append(0)  # Reference camera index
            point_indices.append(point_offset + i)
        
        # Camera 2 observes pts2
        for i, pt in enumerate(pts2):
            points_2d.append(pt)
            camera_indices.append(cam_idx + 1)  # Next camera index (since we added reference camera)
            point_indices.append(point_offset + i)
        
        # Update point offset for the next pair
        point_offset += len(pts1)
    
    points_2d = np.array(points_2d)
    camera_indices = np.array(camera_indices)
    point_indices = np.array(point_indices)
    
    # Run bundle adjustment
    optimized_camera_params, optimized_points_3d = bundle_adjustment(
        points_3d, points_2d, camera_indices, point_indices, camera_params, K)
    
    # Convert optimized camera parameters back to [R|t] format
    optimized_poses = []
    
    # Skip the first camera (reference)
    for params in optimized_camera_params[1:]:
        angle_axis = params[:3]
        t = params[3:6].reshape(3, 1)
        
        # Convert angle-axis to rotation matrix
        R = Rotation.from_rotvec(angle_axis).as_matrix()
        
        # Store as tuple to match your original format
        optimized_poses.append((R, t))
    
    return optimized_poses, optimized_points_3d, optimized_camera_params


def bundle_adjustment(points_3d, points_2d, camera_indices, point_indices, camera_params, K):
    """
    Perform bundle adjustment to optimize camera poses and 3D points.
    
    Args:
        points_3d: 3D points in world coordinates (N, 3)
        points_2d: 2D points in image coordinates (M, 2)
        camera_indices: Camera index for each 2D point (M,)
        point_indices: 3D point index for each 2D point (M,)
        camera_params: Initial camera parameters (rotation and translation) (num_cameras, 6)
                      where each row is [rx, ry, rz, tx, ty, tz]
        K: Camera intrinsic matrix (3, 3)
        
    Returns:
        optimized_camera_params: Optimized camera parameters
        optimized_points_3d: Optimized 3D points
    """
    import scipy.optimize as optimize
    from scipy.sparse import lil_matrix
    from scipy.spatial.transform import Rotation
    
    # Number of cameras and points
    n_cameras = len(np.unique(camera_indices))
    n_points = len(points_3d)
    n_observations = len(points_2d)
    
    # Create parameter vector
    n_camera_params = 6  # 3 for rotation, 3 for translation
    x0 = np.hstack([camera_params.ravel(), points_3d.ravel()])
    
    # Create sparsity matrix for Jacobian
    A = create_sparsity_matrix(n_cameras, n_points, camera_indices, point_indices, n_camera_params)
    
    # Define the cost function
    def objective_function(params):
        """Calculate reprojection error."""
        camera_params = params[:n_cameras * n_camera_params].reshape(n_cameras, n_camera_params)
        points_3d = params[n_cameras * n_camera_params:].reshape(n_points, 3)
        
        # Project points into each camera and calculate reprojection error
        reprojection_errors = []
        
        for i in range(len(points_2d)):
            cam_idx = camera_indices[i]
            pt_idx = point_indices[i]
            
            # Get camera parameters
            cam_params = camera_params[cam_idx]
            angle_axis = cam_params[:3]
            translation = cam_params[3:6]
            
            # Get 3D point
            point_3d = points_3d[pt_idx]
            
            # Convert angle-axis to rotation matrix
            rotation = Rotation.from_rotvec(angle_axis).as_matrix()
            
            # Project the point: rotate, translate, and apply camera intrinsics
            point_cam = rotation @ point_3d + translation
            
            # Apply camera intrinsics
            point_proj = K @ point_cam
            
            # Handle division by zero
            if abs(point_proj[2]) > 1e-10:
                point_proj = point_proj[:2] / point_proj[2]
            else:
                point_proj = np.array([float('inf'), float('inf')])
            
            # Calculate error
            error = point_proj - points_2d[i]
            reprojection_errors.extend(error)
        
        return np.array(reprojection_errors)
    
    # Run optimization
    print("Starting bundle adjustment optimization...")
    result = optimize.least_squares(
        objective_function,
        x0,
        jac_sparsity=A,
        verbose=2,
        x_scale='jac',
        ftol=1e-4,
        method='trf',
        max_nfev=100
    )  # Limit iterations for testing
    
    # Extract optimized parameters
    optimized_params = result.x
    optimized_camera_params = optimized_params[:n_cameras * n_camera_params].reshape(n_cameras, n_camera_params)
    optimized_points_3d = optimized_params[n_cameras * n_camera_params:].reshape(n_points, 3)
    
    return optimized_camera_params, optimized_points_3d


def create_sparsity_matrix(n_cameras, n_points, camera_indices, point_indices, n_camera_params):
    """Create a sparse matrix for the Jacobian structure of the bundle adjustment problem"""
    from scipy.sparse import lil_matrix
    
    m = 2 * len(camera_indices)  # number of residuals (x, y for each observation)
    n = n_cameras * n_camera_params + n_points * 3  # number of parameters
    
    A = lil_matrix((m, n), dtype=int)
    
    i = np.arange(len(camera_indices))
    for s in range(n_camera_params):
        A[2 * i, camera_indices * n_camera_params + s] = 1
        A[2 * i + 1, camera_indices * n_camera_params + s] = 1
    
    for s in range(3):
        A[2 * i, n_cameras * n_camera_params + point_indices * 3 + s] = 1
        A[2 * i + 1, n_cameras * n_camera_params + point_indices * 3 + s] = 1
    
    return A


def compute_reprojection_error_after_ba(inlier_points, optimized_points_3d, optimized_camera_params, K):
    """
    Compute reprojection error after bundle adjustment
    
    Args:
        inlier_points: List of tuples (pts1, pts2) with 2D matched points
        optimized_points_3d: Optimized 3D points
        optimized_camera_params: Raw optimized camera parameters from bundle adjustment
        K: Camera intrinsic matrix
    
    Returns:
        errors: Average reprojection errors for each image pair
    """
    from scipy.spatial.transform import Rotation
    
    errors = []
    
    point_offset = 0
    
    for i, (pts1, pts2) in enumerate(inlier_points):
        # Get camera parameters
        ref_params = optimized_camera_params[0]  # Reference camera
        cam_params = optimized_camera_params[i + 1]  # Current camera
        
        # Get rotation and translation
        R_ref = Rotation.from_rotvec(ref_params[:3]).as_matrix()
        t_ref = ref_params[3:6]
        
        R_cam = Rotation.from_rotvec(cam_params[:3]).as_matrix()
        t_cam = cam_params[3:6]
        
        # Get 3D points for this pair
        pts3d = optimized_points_3d[point_offset:point_offset + len(pts1)]
        
        # Project 3D points into reference camera
        ref_errors = []
        for j, pt3d in enumerate(pts3d):
            # Project to reference camera
            pt_cam = R_ref @ pt3d + t_ref
            pt_img = K @ pt_cam
            if pt_img[2] != 0:
                pt_img = pt_img[:2] / pt_img[2]
            else:
                pt_img = np.zeros(2)
            
            # Calculate error
            error = np.linalg.norm(pt_img - pts1[j])
            ref_errors.append(error)
        
        # Project 3D points into second camera
        cam_errors = []
        for j, pt3d in enumerate(pts3d):
            # Project to second camera
            pt_cam = R_cam @ pt3d + t_cam
            pt_img = K @ pt_cam
            if pt_img[2] != 0:
                pt_img = pt_img[:2] / pt_img[2]
            else:
                pt_img = np.zeros(2)
            
            # Calculate error
            error = np.linalg.norm(pt_img - pts2[j])
            cam_errors.append(error)
        
        # Average errors for this pair
        pair_errors = np.mean(ref_errors + cam_errors)
        errors.append(pair_errors)
        
        # Update point offset
        point_offset += len(pts1)
    
    return np.array(errors)





if __name__ == "__main__":
    current_directory = os.path.dirname(__file__)
    folder_path = os.path.join(current_directory, "images")

    ## CHARGE ET PREPARE LES IMAGES
    shrink=0.2
    images = load_and_preprocess_images(folder_path, shrink)

    ## DETECTE LES POINTS SIFT ET CALCULE LEURS DESCRIPTEURS
    keypoints, descriptors = detect_sift_features(images)

    ## EFFECTUE LA CORRESPONDANCE ENTRE DESCRIPTEURS SIFT DES DEUX IMAGES
    ratio_thresh=0.75
    matches = match_keypoints(images, keypoints, descriptors, ratio_thresh)


    ## DEFINITION DE LA MATRICE INTRINSEQUE DE LA CAMERA K
    K = np.array([[1.31813831e+03, 0.00000000e+00, 2.78379651e+02],
                [0.00000000e+00, 8.40628098e+02, 1.65577677e+02],
                [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]])

    ## CALCULE LES MATRICES ESSENTIALS E
    essential_matrices, inlier_points = compute_essential_matrix(keypoints, matches, K)

    ## CALCUL DE LA ROTATION ET TRANSLATION DE LA CAMERA
    poses = recover_camera_poses(essential_matrices, inlier_points, K)

    ## TRIANGULATION DES POINTS POUR GENERER UN NUAGE 3D
    all_pts3d, projection_matrices, flat_cloud = triangulate_points_reference_based(inlier_points, poses, K)
    # all_pts3d, projection_matrices, flat_cloud = triangulate_points_sequential(inlier_points, poses, K)

    ## CALCUL L'ERREUR DE PROJECTION
    errors = compute_reprojection_error_reference_based(inlier_points, all_pts3d, projection_matrices)
    # errors = compute_reprojection_error_sequential(inlier_points, all_pts3d, projection_matrices)

    ## COMPUTE DISPARITY
    for i in range(1, len(images)):
        print(f"Disparité entre image 1 et image {i+1}")
        compute_and_show_disparity(images[0], images[i], idx1=1, idx2=i+1)


    ## VISULAISER LE NUAGE 3D
    visualize_point_cloud(flat_cloud)
    ## VISULAISER LE NUAGE 3D AVEC LE MOVEMENT DE LA CAMERA
    visualize_point_cloud_with_cameras(flat_cloud, poses)


    ## OPTIMISATION BUNDLE ADJUSTEMENT
    optimized_poses, optimized_points_3d, optimized_camera_params = run_bundle_adjustment(all_pts3d, inlier_points, poses, K)

    optimized_errors = compute_reprojection_error_after_ba(inlier_points, optimized_points_3d, optimized_camera_params, K)
    print(f"Average reprojection error before optimization: {np.mean(errors):.4f}")
    print(f"Average reprojection error after optimization: {np.mean(optimized_errors):.4f}")


    