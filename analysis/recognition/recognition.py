from __future__ import division
import cv2
import onnx
import onnxruntime
from . import face_align


class Recognition:
    """Face recognition model for computing face embeddings."""

    def __init__(self, model_file=None, session=None):
        """
        Initialize Recognition model.
        
        Args:
            model_file: Path to ONNX model file.
            session: Pre-initialized ONNX runtime session.
        """
        assert model_file is not None
        self.model_file = model_file
        self.session = session
        self.taskname = 'recognition'
        find_sub = False
        find_mul = False
        model = onnx.load(self.model_file)
        graph = model.graph
        for nid, node in enumerate(graph.node[:8]):
            if node.name.startswith('Sub') or node.name.startswith('_minus'):
                find_sub = True
            if node.name.startswith('Mul') or node.name.startswith('_mul'):
                find_mul = True
        if find_sub and find_mul:
            input_mean = 0.0
            input_std = 1.0
        else:
            input_mean = 127.5
            input_std = 127.5
        self.input_mean = input_mean
        self.input_std = input_std
        if self.session is None:
            self.session = onnxruntime.InferenceSession(self.model_file, None)
        input_cfg = self.session.get_inputs()[0]
        input_shape = input_cfg.shape
        input_name = input_cfg.name
        self.input_size = tuple(input_shape[2:4][::-1])
        self.input_shape = input_shape
        outputs = self.session.get_outputs()
        output_names = []
        for out in outputs:
            output_names.append(out.name)
        self.input_name = input_name
        self.output_names = output_names
        assert len(self.output_names)==1
        self.output_shape = outputs[0].shape

    def prepare(self, ctx, **kwargs):
        """
        Prepare model for inference.
        
        Args:
            ctx: Context ID (-1 for CPU).
            **kwargs: Optional parameters.
        """
        if ctx<0:self.session.set_providers(['CPUExecutionProvider'])

    def embedding(self, img, face):
        """
        Compute face embedding from image and face keypoints.
        
        Args:
            img: Input image in BGR format.
            face: Face object containing keypoints.
            
        Returns:
            Face embedding vector.
        """
        aimg = face_align.norm_crop(img, landmark=face.kps)
        face.embedding = self.get_feat(aimg).flatten()
        return face.embedding


    def get_feat(self, imgs):
        """
        Extract features from input images.
        
        Args:
            imgs: Single image or list of images.
            
        Returns:
            Feature embeddings.
        """
        if not isinstance(imgs, list):
            imgs = [imgs]
        input_size = self.input_size

        # 预处理
        blob = cv2.dnn.blobFromImages(imgs, 1.0 / self.input_std, input_size, (self.input_mean, self.input_mean, self.input_mean), swapRB=True)
        net_out = self.session.run(self.output_names, {self.input_name: blob})[0]
        return net_out



