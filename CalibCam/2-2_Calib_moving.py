import pickle
import os
import numpy as np
import torch
import roma
import tqdm


from lib.rel_rt_transf import RelTransfRt

def average_quaternion_torch(Q, weights=None):
    if weights is None:
        weights = torch.ones(len(Q), device=Q.device) / len(Q)
    A = torch.zeros((4, 4), device=Q.device)
    weight_sum = torch.sum(weights)

    oriented_Q = ((Q[:, 0:1] > 0).float() - 0.5) * 2 * Q
    A = torch.einsum("bi,bk->bik", (oriented_Q, oriented_Q))
    A = torch.sum(torch.einsum("bij,b->bij", (A, weights)), 0)
    A /= weight_sum

    q_avg = torch.linalg.eigh(A)[1][:, -1]
    if q_avg[0] < 0:
        return -q_avg
    return q_avg


@torch.no_grad()
def validation(
        cam_Rt: RelTransfRt,
        aruco_rel_quat,
        aruco_rel_trans,
        rquat_ls_tensor,
        tvec_ls_tensor,
        obj_id_ls_tensor,
        corners_ls_tensor,
        obj_pts_ls_tensor,
        cam_K,
        num_aruco = 24,
    ):
    one_aruco = obj_pts_ls_tensor[0]
    fake_aruco_ls = [one_aruco]
    for i in range(num_aruco-1):
        T_i = cam_Rt.get_n2m_Rt(0, i+1)
        aruco_i = one_aruco @ T_i[:3, :3].T + T_i[:3, 3]
        fake_aruco_ls.append(aruco_i)

    fake_aruco_ls = torch.stack(fake_aruco_ls, dim=0)

    error_ls = []
    for i in tqdm.trange(len(obj_id_ls_tensor)):
        # frame_i

        for j in range(len(obj_id_ls_tensor[i])):
            # aruco_j
            rq = rquat_ls_tensor[i][j]
            rm = roma.unitquat_to_rotmat(rq)
            t = tvec_ls_tensor[i][j]
            
            aruco_ind_j = obj_id_ls_tensor[i][j]
            fake_aruco_ls_j = fake_aruco_ls - fake_aruco_ls[[aruco_ind_j]].mean(-2, keepdim=True)
            fake_aruco_cam_j = torch.einsum("abc,dc->abd", fake_aruco_ls_j, rm)
            fake_aruco_cam_j = fake_aruco_cam_j + t

            fake_aruco_2d_j = torch.einsum("abc,dc->abd", fake_aruco_cam_j, cam_K)
            fake_aruco_2d_j = fake_aruco_2d_j[..., :2] / fake_aruco_2d_j[..., 2:3]

            reord_fk_2d_j = fake_aruco_2d_j[obj_id_ls_tensor[i]]
            error_j = corners_ls_tensor[i] - reord_fk_2d_j
            error_j = torch.norm(error_j, dim=-1).mean(-1)
            error_ls.append(error_j)

    error_ls = torch.cat(error_ls, dim=0)
    print(f"Average error: {error_ls.mean()}")


def get_moving_data(
        rvec_ls, 
        tvec_ls,
        obj_id_ls, 
        corners_ls, 
        obj_pts_ls, 
        cam_K, 
        init_ind = [0], 
        num_aruco = 24,
        num_epoch = 1000,
        accumulate_num = 100,
):
    # to tensor
    valid_ind = []
    rquat_ls_tensor = []
    tvec_ls_tensor = []
    obj_id_ls_tensor = []

    corners_ls_tensor = []
    obj_pts_ls_tensor = []
    for i in range(len(rvec_ls)):
        if rvec_ls[i] is not None:
            rquat_ls_tensor.append(roma.rotvec_to_unitquat(torch.tensor(rvec_ls[i])).float())
            tvec_ls_tensor.append(torch.tensor(tvec_ls[i]).float())
            obj_id_ls_tensor.append(torch.tensor(obj_id_ls[i]))
            corners_ls_tensor.append(torch.tensor(corners_ls[i]).float())
            obj_pts_ls_tensor.append(torch.tensor(obj_pts_ls[i]).float())
            valid_ind.append(i)

    rejected_ind = list(set(range(len(rvec_ls))) - set(valid_ind))

    cam_K = torch.tensor(cam_K).float()

    # set initial values
    def get_initial_values(init_ind):
        aruco_rel_quat = torch.zeros(num_aruco - 1, 4)
        aruco_rel_trans = torch.zeros(num_aruco - 1, 3)
        for i in range(num_aruco - 1):
            ind_i = torch.where(obj_id_ls_tensor[init_ind] == i)[0]
            ind_i1 = torch.where(obj_id_ls_tensor[init_ind] == i+1)[0]

            if len(ind_i) == 0 or len(ind_i1) == 0:
                aruco_rel_quat[i].fill_(torch.nan)
                aruco_rel_trans[i].fill_(torch.nan)
                continue

            ind_i = ind_i[0]
            ind_i1 = ind_i1[0]

            rq_i = rquat_ls_tensor[init_ind][ind_i]
            rq_i1 = rquat_ls_tensor[init_ind][ind_i1]
            rmat_i = roma.unitquat_to_rotmat(rq_i)
            rmat_i1 = roma.unitquat_to_rotmat(rq_i1)

            tv_i = tvec_ls_tensor[init_ind][ind_i]
            tv_i1 = tvec_ls_tensor[init_ind][ind_i1]

            T_i = torch.eye(4)
            T_i[:3, :3] = rmat_i
            T_i[:3, 3] = tv_i
            T_i1 = torch.eye(4)
            T_i1[:3, :3] = rmat_i1
            T_i1[:3, 3] = tv_i1
            T_rel = torch.linalg.inv(T_i) @ T_i1

            rmat_rel = T_rel[:3, :3]
            rq_rel = roma.rotmat_to_unitquat(rmat_rel)
            t_rel = T_rel[:3, 3]

            aruco_rel_quat[i] = rq_rel
            aruco_rel_trans[i] = t_rel

        return aruco_rel_quat, aruco_rel_trans

    aruco_rel_quat_ls, aruco_rel_trans_ls = [], []
    for i in init_ind:
        aruco_rel_quat_i, aruco_rel_trans_i = get_initial_values(i)
        aruco_rel_quat_ls.append(aruco_rel_quat_i)
        aruco_rel_trans_ls.append(aruco_rel_trans_i)

    aruco_rel_quat_ls = torch.stack(aruco_rel_quat_ls, dim=0)
    aruco_rel_trans_ls = torch.stack(aruco_rel_trans_ls, dim=0)

    aruco_rel_quat = torch.zeros_like(aruco_rel_quat_ls[0])
    aruco_rel_trans = torch.zeros_like(aruco_rel_trans_ls[0])
    for i in range(aruco_rel_quat.shape[0]):
        quat_ls = []
        trans_sum = 0
        trans_num = 0
        for k in range(aruco_rel_quat_ls.shape[0]):
            if not torch.isnan(aruco_rel_quat_ls[k, i, 0]):
                quat_ls.append(aruco_rel_quat_ls[k, i])
            if not torch.isnan(aruco_rel_trans_ls[k, i, 0]):
                trans_sum += aruco_rel_trans_ls[k, i]
                trans_num += 1

        aruco_rel_quat[i] = average_quaternion_torch(torch.stack(quat_ls, dim=0))
        aruco_rel_trans[i] = trans_sum / trans_num

    aruco_rel_trans[:, 2] = 0
    init_aruco_rel_quat = aruco_rel_quat.clone()
    init_aruco_rel_trans = aruco_rel_trans.clone()

    print("initial relative translation of aruco:")
    print(aruco_rel_trans)

    # set optimization variables
    for i in range(len(rquat_ls_tensor)):

        rquat_ls_tensor[i].requires_grad = True
        tvec_ls_tensor[i].requires_grad = True
    aruco_rel_quat.requires_grad = True
    aruco_rel_trans.requires_grad = True

    cam_Rt = RelTransfRt(aruco_rel_quat, aruco_rel_trans)

    optimizer = torch.optim.AdamW(
        [
            {'params': rquat_ls_tensor, 'lr': 1e-3},
            {'params': tvec_ls_tensor, 'lr': 1},
            {'params': aruco_rel_quat, 'lr': 1e-3},
            {'params': aruco_rel_trans, 'lr': 1e-1},
        ],
        weight_decay=1e-4,
        betas=(0.9, 0.999)

    )

    milestone = [50, 100, 150]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestone, gamma=0.3)


    validation(
        cam_Rt,
        aruco_rel_quat,
        aruco_rel_trans,
        rquat_ls_tensor,
        tvec_ls_tensor,
        obj_id_ls_tensor,
        corners_ls_tensor,
        obj_pts_ls_tensor,
        cam_K,
    )

    for epoch in range(num_epoch):
        rand_ind = torch.randperm(len(rquat_ls_tensor))
        m = 0
        loss = torch.tensor(-1)
        bar = tqdm.tqdm(rand_ind, desc=f"Epoch {epoch}, LR: {optimizer.param_groups[0]['lr']}, Loss: {loss.item()}")
        for i in bar:

            one_aruco = obj_pts_ls_tensor[0]
            fake_aruco_ls = [one_aruco]
            for n in range(num_aruco-1):
                T_n = cam_Rt.get_n2m_Rt(0, n+1)
                aruco_n = one_aruco @ T_n[:3, :3].T + T_n[:3, 3]
                fake_aruco_ls.append(aruco_n)
            fake_aruco_ls = torch.stack(fake_aruco_ls, dim=0)

            error_ls = []
            for j in range(len(obj_id_ls_tensor[i])):
                rq = rquat_ls_tensor[i][j]
                rm = roma.unitquat_to_rotmat(rq)
                t = tvec_ls_tensor[i][j]
                

                aruco_ind_j = obj_id_ls_tensor[i][j]
                fake_aruco_ls_j = fake_aruco_ls - fake_aruco_ls[[aruco_ind_j]].mean(-2, keepdim=True)
                fake_aruco_cam_j = torch.einsum("abc,dc->abd", fake_aruco_ls_j, rm)
                fake_aruco_cam_j = fake_aruco_cam_j + t

                fake_aruco_2d_j = torch.einsum("abc,dc->abd", fake_aruco_cam_j, cam_K)
                fake_aruco_2d_j = fake_aruco_2d_j[..., :2] / fake_aruco_2d_j[..., 2:3]

                reord_fk_2d_j = fake_aruco_2d_j[obj_id_ls_tensor[i]]
                error_j = corners_ls_tensor[i] - reord_fk_2d_j
                error_j = torch.norm(error_j, dim=-1).mean(-1)
                error_ls.append(error_j)

            error_ls = torch.cat(error_ls, dim=0)
            loss_error = error_ls.mean()
            loss_plane = aruco_rel_trans[:, 2].abs().mean()
            loss = loss_error + loss_plane * 3
            loss.backward()

            bar.set_description(f"Epoch {epoch}, LR: {optimizer.param_groups[0]['lr']}, Loss: {loss.item():.4f}, Error: {loss_error.item():.4f}, Plane: {loss_plane.item():.4f}")

            if m % accumulate_num == 0:
                optimizer.step()
                optimizer.zero_grad()
            m += 1

        scheduler.step()
        validation(
            cam_Rt,
            aruco_rel_quat,
            aruco_rel_trans,
            rquat_ls_tensor,
            tvec_ls_tensor,
            obj_id_ls_tensor,
            corners_ls_tensor,
            obj_pts_ls_tensor,
            cam_K,
        )

        u = 0
        for i in range(len(rvec_ls)):
            if rvec_ls[i] is not None:
                rvec_ls[i] = roma.unitquat_to_rotvec(rquat_ls_tensor[u]).clone().detach().cpu().numpy()
                tvec_ls[i] = tvec_ls_tensor[u].clone().detach().cpu().numpy()
                u += 1

        output_dir = "../../data/rs_calibration/result"
        os.makedirs(output_dir, exist_ok=True)
        save_data = {
            "rvec_ls": rvec_ls,
            "tvec_ls": tvec_ls,
            "aruco_rel_quat": aruco_rel_quat.clone().detach().cpu().numpy(),
            "aruco_rel_trans": aruco_rel_trans.clone().detach().cpu().numpy(),
            "init_aruco_rel_quat": init_aruco_rel_quat.clone().detach().cpu().numpy(),
            "init_aruco_rel_trans": init_aruco_rel_trans.clone().detach().cpu().numpy(),
        }


        with open(os.path.join(output_dir, f"epoch_{epoch}_calib_data.pkl"), "wb") as f:
            pickle.dump(save_data, f)

        print("reletive translation of aruco:")
        print(aruco_rel_trans)



if __name__ == "__main__":
    data_dir = "../../data/rs_calibration"
    output_dir = "../../data/rs_calibration/result"


    from lib.camera_info import REALSENSE
    cam_K = REALSENSE["817412070379"]["1080P"]["INTRINSIC"]
    with open(os.path.join(data_dir, "aruco_pose_data.pkl"), "rb") as f:
        data = pickle.load(f)

    rvec_ls = data["rvec_ls"]
    tvec_ls = data["tvec_ls"]
    obj_id_ls = data["obj_id_ls"]
    corners_ls = data["corners_ls"]
    obj_pts_ls = data["obj_pts_ls"]

    get_moving_data(rvec_ls, tvec_ls, obj_id_ls, corners_ls, obj_pts_ls, cam_K, init_ind=list(range(0, 450, 5)))

