from __future__ import division
import glob
import os
import cv2
import numpy as np
import torch
from torch.autograd import Variable
import torch.nn.functional as F
from PIL import Image
from .direction import Hopenet
import os.path as osp
import onnxruntime
from .emotion import resmasking
from .recognition import Recognition
from .detection import RetinaFace
from .configs import *



class Analysis(object):
    """Main class for face analysis including detection, recognition, emotion and direction estimation."""

    def __init__(self, root=os.path.dirname(__file__), providers=['CPUExecutionProvider']):
        """
        Initialize the Analysis class.
        
        Args:
            root: Root directory containing model weights.
            providers: ONNX runtime providers (e.g., ['CPUExecutionProvider'], ['CUDAExecutionProvider']).
        """
        self.models = {}
        self.model_dir = os.path.join(root, 'weights')
        model_files = glob.glob(osp.join(self.model_dir, "*"))
        for model_file in model_files:
            model = self.get_model(model_file, providers=providers)
            if model is None:
                print(f'model {model_file} read error')
            self.models[model.taskname] = model
        assert 'detection' in self.models
        assert 'recognition' in self.models
        assert 'emotion' in self.models
        assert 'direction' in self.models
        assert len(self.models) == 4


        self.idx_tensor = torch.FloatTensor([idx for idx in range(66)]).cuda()

    def get_detect_and_embed(self, img):
        """
        Detect faces in the image and compute face embeddings.
        
        Args:
            img: Input image in BGR format.
            
        Returns:
            List of Face objects with detection info and embeddings.
        """
        bboxes, kpss = self.models['detection'].detect(img, max_num=0, metric='default')
        if bboxes.shape[0] == 0:
            return []
        ret = []
        for i in range(bboxes.shape[0]):
            bbox = bboxes[i, 0:4]
            det_score = bboxes[i, 4]
            kps = None
            if kpss is not None:
                kps = kpss[i]
            face = Face(bbox=bbox, kps=kps, det_score=det_score)

            self.models['recognition'].embedding(img, face) # 人脸编码

            ret.append(face)
        return ret

    def get_emotion(self, face):
        """
        Predict emotion from a face image.
        
        Args:
            face: Face image array (224x224x3).
            
        Returns:
            Emotion label string (e.g., 'Happy', 'Sad', 'Anger').
        """
        face = torch.from_numpy(face.transpose(2, 0, 1))
        face = face.cuda() / 255

        face = torch.unsqueeze(face, dim=0)  # 增加一个维度
        probably = torch.squeeze(self.models['emotion'](face), 0)
        probably = torch.softmax(probably, 0)
        max_pro, emo_idx = torch.max(probably, dim=0)
        # print(probably, max_pro, emo_idx)
        emo_idx = emo_idx.item()
        emo_label = LABELDICT[emo_idx]
        # print('emo_label: ', emo_label)
        return emo_label

    def get_direction(self, img, threshold=5):
        """
        Estimate head pose direction (yaw, pitch, roll).
        
        Args:
            img: Input face image.
            threshold: Angle threshold for determining direction description.
            
        Returns:
            Tuple containing [yaw, pitch, roll] absolute values and direction description.
        """
        img = Image.fromarray(img)

        # Transform
        img = transformations(img)
        img_shape = img.size()
        img = img.view(1, img_shape[0], img_shape[1], img_shape[2])
        img = Variable(img).cuda()

        yaw, pitch, roll = self.models['direction'](img)

        yaw_predicted = F.softmax(yaw, dim=1)
        pitch_predicted = F.softmax(pitch,dim=1)
        roll_predicted = F.softmax(roll,dim=1)

        # Get continuous predictions in degrees.
        yaw_predicted = torch.sum(yaw_predicted.data[0] * self.idx_tensor) * 3 - 99
        pitch_predicted = torch.sum(pitch_predicted.data[0] * self.idx_tensor) * 3 - 99
        roll_predicted = torch.sum(roll_predicted.data[0] * self.idx_tensor) * 3 - 99


        temp = [abs(int(yaw_predicted.item())), abs(int(pitch_predicted.item())), abs(int(roll_predicted.item()))]
        max_id = temp.index(max(temp))

        # '头左偏', '头右偏', '头仰起', '头低下', '头居中'
        describe = ""
        if max_id == 0: # yaw航向角 控制头部左右旋转
            if yaw_predicted.item() > threshold:
                describe = "头右偏"
            elif yaw_predicted.item() < -(threshold):
                describe = "头左偏"
            else:
                describe = "头居中"
        elif max_id == 1: # pitch俯视角 控制上下旋转
            if pitch_predicted.item() > threshold:
                describe = "头仰起'"
            elif pitch_predicted.item() < -(threshold):
                describe = "头低下"
            else:
                describe = "头居中"
        elif max_id == 2: # roll翻滚角  头部左右摆动
            if roll_predicted.item() > threshold:
                describe = "头左偏"
            elif roll_predicted.item() < -(threshold):
                describe = "头右偏"
            else:
                describe = "头居中"
        else:
            raise ValueError

        return temp, describe

    def get_model(self, model_file, providers=None):
        """
        Load model based on file extension.
        
        Args:
            model_file: Path to the model file.
            providers: ONNX runtime providers.
            
        Returns:
            Loaded model instance (RetinaFace, Recognition, ResMasking, or Hopenet).
        """
        if model_file.endswith("onnx"):
            session = onnxruntime.InferenceSession(model_file, providers=providers)
            outputs = session.get_outputs()
            if len(outputs) == 9:  # 人脸检测
                return RetinaFace(model_file=model_file, session=session)
            elif len(outputs) == 1: # 身份比对
                return Recognition(model_file=model_file, session=session)
            else:
                return None
        elif model_file.endswith("pth"):
            model = resmasking()
            model.load_state_dict(torch.load(model_file)["net"])
            if providers == ['CUDAExecutionProvider']:
                model.cuda()
                model.eval()
            return model
        elif model_file.endswith("pkl"):
            model = Hopenet()
            model.load_state_dict(torch.load(model_file))
            if providers == ['CUDAExecutionProvider']:
                model.cuda()
                model.eval()
            return model
        else:
            raise NameError


    def prepare(self, ctx, det_thresh=0.5, det_size=(640, 640)):
        """
        Prepare models for inference.
        
        Args:
            ctx: Context ID (-1 for CPU, >=0 for GPU device ID).
            det_thresh: Detection threshold.
            det_size: Input size for detection model.
        """
        self.det_thresh = det_thresh
        self.det_size = det_size
        for taskname, model in self.models.items():
            if taskname=='detection':
                model.prepare(ctx, input_size=det_size, det_thresh=det_thresh)
            elif taskname=='recognition':
                model.prepare(ctx)
            else:
                continue

    def forward(self, img, mode="reco", detect_threshold=0.7):
        """
        Perform full face analysis pipeline.
        
        Args:
            img: Input image in BGR format.
            mode: Analysis mode ('reco' for full analysis including emotion and direction).
            detect_threshold: Minimum detection confidence threshold.
            
        Returns:
            List of Face objects with detection, recognition, emotion, and direction info.
        """
        bboxes, kpss = self.models['detection'].detect(img, max_num=0, metric='default')
        if bboxes.shape[0] == 0:
            return []

        ret = []
        for i in range(bboxes.shape[0]):
            bbox = bboxes[i, 0:4]
            det_score = bboxes[i, 4]

            if mode == "reco" and det_score < detect_threshold: continue

            kps = None
            if kpss is not None: kps = kpss[i]

            emo = None

            yaw, pitch, roll, describe = None,None,None,None

            # print('bbox: ', type(bbox), bbox)    # numpy.ndarray
            crop_box = np.array(bbox).astype(np.int32).tolist()
            x_min, y_min, x_max, y_max = crop_box[0], crop_box[1], crop_box[2], crop_box[3]
            crop_face =  img[y_min:y_max,x_min:x_max]

            if mode == "reco":
                # 1. 情绪识别
                try:
                    crop_face = cv2.resize(crop_face, (224, 224))
                except:
                    continue

                emo = self.get_emotion(crop_face)
                # print('emo: ', emo)

                # 2. 头部姿态识别
                [yaw, pitch, roll], describe = self.get_direction(crop_face, threshold = 5)


            face = Face(bbox=bbox, kps=kps, det_score=det_score, emo=emo, direction = (yaw, pitch, roll, describe))

            # 面部编码
            self.models['recognition'].embedding(img, face)  # 人脸编码

            ret.append(face)
        return ret














class Face(dict):
    """Face object to store face detection results and features."""

    def __init__(self, d=None, **kwargs):
        """
        Initialize Face object.
        
        Args:
            d: Dictionary containing face attributes.
            **kwargs: Additional attributes to set (bbox, kps, det_score, emo, direction, embedding).
        """
        if d is None:
            d = {}
        if kwargs:
            d.update(**kwargs)
        for k, v in d.items():
            setattr(self, k, v)


    def __setattr__(self, name, value):
        """
        Set attribute with automatic type conversion for nested dicts.
        
        Args:
            name: Attribute name.
            value: Attribute value.
        """
        if isinstance(value, (list, tuple)):
            value = [self.__class__(x)
                    if isinstance(x, dict) else x for x in value]
        elif isinstance(value, dict) and not isinstance(value, self.__class__):
            value = self.__class__(value)
        super(Face, self).__setattr__(name, value)
        super(Face, self).__setitem__(name, value)

    __setitem__ = __setattr__
