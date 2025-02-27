import torch
import numpy as np
import roma
from scipy.spatial.transform import Rotation as R

class RelTransfRt:
    def __init__(self, cam_R_quat, cam_t):
        self.cam_R_quat = cam_R_quat # (N-1, 4)
        self.cam_t = cam_t # (N-1, 3)

    def get_n2m_Rt(self, n, m):
        assert n <= len(self.cam_R_quat)
        assert m <= len(self.cam_R_quat)
        diff = m - n
        
        if diff > 0:
            direction = 1
            _n = n
            _m = m
        elif diff < 0:
            direction = -1
            _n = m
            _m = n

        else:
            if type(self.cam_R_quat) == torch.Tensor:
                return torch.eye(4)
            else:
                return np.eye(4)
            

        p = list(range(_n, _m))
        Rt = self._multiply_path(p)
        if direction == -1:
            if type(self.cam_R_quat) == torch.Tensor:
                Rt = torch.linalg.inv(Rt)
            else:
                Rt = np.linalg.inv(Rt)
        return Rt
    
    def _multiply_path(self, p,):
        if type(self.cam_R_quat) == torch.Tensor:
            Rt = torch.eye(4)
        else:
            Rt = np.eye(4)

        for i in p:
            if type(self.cam_R_quat) == torch.Tensor:
                cam_i_R = roma.unitquat_to_rotmat(self.cam_R_quat[i])
                cam_i_t = self.cam_t[i]
                cam_i_Rt = torch.cat([cam_i_R, cam_i_t[:, None]], dim=1)
                cam_i_Rt = torch.cat([cam_i_Rt, torch.tensor([[0, 0, 0, 1]])], dim=0)
                Rt = cam_i_Rt @ Rt
            else:
                cam_i_R = R.from_quat(self.cam_R_quat[i]).as_matrix()
                cam_i_t = self.cam_t[i]
                cam_i_Rt = np.concatenate([cam_i_R, cam_i_t[:, None]], axis=1)
                cam_i_Rt = np.vstack([cam_i_Rt, np.array([0, 0, 0, 1])])
                Rt = cam_i_Rt @ Rt
        return Rt