import os

import cv2
import trimesh
import pyrender
import numpy as np
from ..L2_hand import mano_info

os.environ["PYOPENGL_PLATFORM"] = "egl"

# This function is modified from HACO (https://github.com/dqj5182/HACO_RELEASE/blob/main/lib/utils/vis_utils.py)
class ContactRenderer():
    def __init__(self):
        self.default_mesh_color = [255, 255, 230, 255]
        self.contact_mesh_color = [0, 255, 0, 255]

        self.hand_model_mano = trimesh.Trimesh(mano_info['flatten_vert'] * 0.001, mano_info['watertight_face'])


    def render_image(self, scene, img_res, img=None, viewer=False):
        r = pyrender.OffscreenRenderer(viewport_width=img_res, viewport_height=img_res, point_size=1.0)
        color, _ = r.render(scene, flags=pyrender.RenderFlags.RGBA)
        color = color.astype(np.float32) / 255.0

        if img is not None:
            valid_mask = (color[:, :, -1] > 0)[:, :, np.newaxis]
            input_img = img.detach().cpu().numpy()
            output_img = (color[:, :, :-1] * valid_mask + (1 - valid_mask) * input_img)
        else:
            output_img = color
        return output_img

    def create_scene(self, mesh, img, focal_length=5000, camera_center=250, img_res=500):
        # Setup the scene
        scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0],
                            ambient_light=(0.3, 0.3, 0.3))
        # add mesh for camera
        camera_pose = np.eye(4)
        camera_rotation = np.eye(3, 3)
        camera_translation = np.array([0., 0, 2.5])
        camera_pose[:3, :3] = camera_rotation
        camera_pose[:3, 3] = camera_rotation @ camera_translation

        pyrencamera = pyrender.camera.IntrinsicsCamera(
            fx=focal_length, fy=focal_length,
            cx=camera_center, cy=camera_center)
        scene.add(pyrencamera, pose=camera_pose)

        # create and add light
        light = pyrender.PointLight(color=[1.0, 1.0, 1.0], intensity=1)
        light_pose = np.eye(4)
        for lp in [[1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, -1, 1]]:
            light_pose[:3, 3] = mesh.vertices.mean(0) + np.array(lp)
            # out_mesh.vertices.mean(0) + np.array(lp)
            scene.add(light, pose=light_pose)

        # add body mesh
        material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            alphaMode='OPAQUE',
            baseColorFactor=(1.0, 1.0, 0.9, 1.0))

        mesh_images = []

        # resize input image to fit the mesh image height
        img_height = img_res
        img_width = int(img_height * img.shape[1] / img.shape[0])
        img = cv2.resize(img, (img_width, img_height))
        mesh_images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        for sideview_angle in [0, 90, 180, 270]:
            out_mesh = mesh.copy()
            rot = trimesh.transformations.rotation_matrix(
                np.radians(sideview_angle), [0, 1, 0])
            out_mesh.apply_transform(rot)
            out_mesh = pyrender.Mesh.from_trimesh(
                out_mesh,
                material=material)
            mesh_pose = np.eye(4)
            scene.add(out_mesh, pose=mesh_pose, name='mesh')

            output_img = self.render_image(scene, img_res)
            output_img = (output_img * 255).astype(np.uint8)
            output_img = cv2.cvtColor(output_img, cv2.COLOR_RGBA2RGB)
            mesh_images.append(output_img)

            # delete the previous mesh
            prev_mesh = scene.get_nodes(name='mesh').pop()
            scene.remove_node(prev_mesh)

        # show upside down view
        for topview_angle in [90, 270]:
            out_mesh = mesh.copy()
            rot = trimesh.transformations.rotation_matrix(
                np.radians(topview_angle), [1, 0, 0])
            out_mesh.apply_transform(rot)
            out_mesh = pyrender.Mesh.from_trimesh(
                out_mesh,
                material=material)
            mesh_pose = np.eye(4)
            scene.add(out_mesh, pose=mesh_pose, name='mesh')

            output_img = self.render_image(scene, img_res)
            output_img = (output_img * 255).astype(np.uint8)
            output_img = cv2.cvtColor(output_img, cv2.COLOR_RGBA2RGB)
            mesh_images.append(output_img)

            # delete the previous mesh
            prev_mesh = scene.get_nodes(name='mesh').pop()
            scene.remove_node(prev_mesh)

        # stack images
        IMG = np.hstack(mesh_images)
        return IMG


    def render_palmar(self, colorred_mesh, focal_length=5000, camera_center=250, img_res=500):

        # Setup the scene
        scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0],
                            ambient_light=(0.3, 0.3, 0.3))
        # add mesh for camera
        camera_pose = np.eye(4)
        camera_rotation = np.eye(3, 3)
        camera_translation = np.array([0., 0, 2.5])
        camera_pose[:3, :3] = camera_rotation
        camera_pose[:3, 3] = camera_rotation @ camera_translation

        pyrencamera = pyrender.camera.IntrinsicsCamera(
            fx=focal_length, fy=focal_length,
            cx=camera_center, cy=camera_center)
        scene.add(pyrencamera, pose=camera_pose)

        # create and add light
        light = pyrender.PointLight(color=[1.0, 1.0, 1.0], intensity=1)
        light_pose = np.eye(4)
        for lp in [[1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, -1, 1]]:
            light_pose[:3, 3] = colorred_mesh.vertices.mean(0) + np.array(lp)
            # out_mesh.vertices.mean(0) + np.array(lp)
            scene.add(light, pose=light_pose)

        # show upside down view
        for topview_angle in [270]:
            out_mesh = colorred_mesh.copy()
            rot = trimesh.transformations.rotation_matrix(
                np.radians(topview_angle), [1, 0, 0])
            out_mesh.apply_transform(rot)
            out_mesh = pyrender.Mesh.from_trimesh(out_mesh)
            mesh_pose = np.eye(4)
            scene.add(out_mesh, pose=mesh_pose, name='mesh')

            output_img = self.render_image(scene, img_res)
            output_img = (output_img * 255).astype(np.uint8)
            output_img = cv2.cvtColor(output_img, cv2.COLOR_RGBA2RGB)

            # delete the previous mesh
            prev_mesh = scene.get_nodes(name='mesh').pop()
            scene.remove_node(prev_mesh)

        output_img = cv2.rotate(output_img, cv2.ROTATE_90_CLOCKWISE)

        # move hand to the center of the image
        mid_point = (272, 285)
        new_mid_point = (output_img.shape[1]//2, output_img.shape[0]//2)
        transl = np.array(mid_point) - np.array(new_mid_point)
        new_img = np.zeros_like(output_img) + 255
        new_img[:output_img.shape[0]-transl[1], :output_img.shape[1]-transl[0]] = output_img[transl[1]:, transl[0]:]

        return new_img


    def render_palmar_with_contact(self, contact):
        vis_contact = contact == 1.

        for vert in range(self.hand_model_mano.visual.vertex_colors.shape[0]):
            self.hand_model_mano.visual.vertex_colors[vert] = self.default_mesh_color
        self.hand_model_mano.visual.vertex_colors[vis_contact] = self.contact_mesh_color
        self.hand_model_mano.visual.vertex_colors = np.asarray(
            self.hand_model_mano.visual.vertex_colors, dtype=np.uint8
        )
        return self.render_palmar(self.hand_model_mano)

    def render_palmar_with_color(self, color_ls):
        for vert in range(self.hand_model_mano.visual.vertex_colors.shape[0]):
            self.hand_model_mano.visual.vertex_colors[vert] = color_ls[vert]
        self.hand_model_mano.visual.vertex_colors = np.asarray(
            self.hand_model_mano.visual.vertex_colors, dtype=np.uint8
        )
        return self.render_palmar(self.hand_model_mano)


