import os
import cv2
from analysis import Analysis
import numpy as np
from sklearn import preprocessing
from PIL import ImageFont, Image, ImageDraw


class Test(object):
    def __init__(self, gpu_id=0, face_db='db', threshold=1.24, det_thresh=0.50, det_size=(480, 480)):
        self.gpu_id = gpu_id
        self.face_db = face_db
        self.threshold = threshold
        self.det_thresh = det_thresh
        self.det_size = det_size
        self.model = Analysis(providers=['CUDAExecutionProvider'])   # gpu
        # self.model = Analysis(providers=['CPUExecutionProvider'])  # cpu
        self.model.prepare(ctx=self.gpu_id, det_thresh=self.det_thresh, det_size=self.det_size)

        # 人脸库的人脸特征
        self.faces_embedding = list()
        # 加载人脸库中的人脸
        self.load_faces(self.face_db)

    # 加载人脸库
    def load_faces(self, face_db_path):
        if not os.path.exists(face_db_path):
            os.makedirs(face_db_path)
        for root, dirs, files in os.walk(face_db_path):
            for file in files:
                try:
                    file_dict = np.load(os.path.join(root, file), allow_pickle=True)
                except:
                    raise IOError
                self.faces_embedding.append(file_dict.item())


    # 人脸比对
    def recognition(self, image):

        faces = self.model.forward(image, mode='reco')
        # print("faces: ", faces)

        results = list()
        for face in faces:
            result = dict()
            result["score"] = face.det_score
            result["emo"] = face.emo
            result["direction"] = face.direction
            result["bbox"] = np.array(face.bbox).astype(np.int32).tolist()
            result["kps"] = np.array(face.kps).astype(np.int32).tolist()
            embedding = np.array(face.embedding).reshape((1, -1))
            embedding = preprocessing.normalize(embedding)
            result["embedding"] = embedding
            user_name = "N"
            for com_face in self.faces_embedding:
                r = self.feature_compare(embedding, com_face["feature"], self.threshold)
                if r:
                    user_name = com_face["user_name"]
            result['user_name'] = user_name
            results.append(result)
        return results

    @staticmethod
    def feature_compare(feature1, feature2, threshold):
        dist = np.sum(np.square(np.subtract(feature1, feature2)), 1)
        if dist < threshold:
            return True
        else:
            return False


    # 人脸注册
    def register(self, image, user_name):
        faces = self.model.get_detect_and_embed(image)
        if len(faces) != 1:
            return '检测不到人脸'

        # 判断人脸是否存在
        embedding = np.array(faces[0].embedding).reshape((1, -1))
        embedding = preprocessing.normalize(embedding)
        is_exits = False
        for com_face in self.faces_embedding:
            r = self.feature_compare(embedding, com_face["feature"], self.threshold)
            if r:
                is_exits = True
        if is_exits:
            return '该用户已存在'

        saving = {
            "user_name": user_name,
            "feature": embedding
        }

        # 符合注册条件，同时把特征添加到人脸特征库中()
        np.save(os.path.join(self.face_db, f'{user_name}.npy'), saving)
        self.faces_embedding.append(saving)
        return "注册成功"


    def draw(self, img, faces):
        for i in range(len(faces)):
            face = faces[i]
            box = face['bbox']
            # draw  box
            cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 2)

            yaw, pitch, roll, describe = face['direction']

            # draw text
            img = Image.fromarray(img)
            draw = ImageDraw.Draw(img)
            draw.text((box[0], box[1]), face['user_name'], (255, 0, 255), font=ImageFont.truetype("font/simsun.ttc", 40, encoding="utf-8")) # class
            draw.text((box[0], int((box[1]+box[3])/2)), describe, (255, 0, 255), font=ImageFont.truetype("font/simsun.ttc", 40, encoding="utf-8")) # class
            draw.text((box[0], box[3]), face['emo'], (255, 0, 255), font=ImageFont.truetype("font/simsun.ttc", 40, encoding="utf-8")) # class
            img = cv2.resize(np.asarray(img), dsize=(0, 0), fx=1, fy=1)


            # draw kps
            if face['kps'] is not None:
                kps = face['kps']
                for l in range(len(kps)):
                    color = (0, 0, 255)
                    if l == 2:
                        color = (0, 255, 0)
                    cv2.circle(img, (kps[l][0], kps[l][1]), 1, color, 2)

        # cv2.imshow("", img)
        # cv2.waitKey(0)
        return img


if __name__ == '__main__':
    reco = Test()

    cap = cv2.VideoCapture(0)
    saveresvideo = False
    if saveresvideo:
        out = cv2.VideoWriter('output_1.mp4',
                      cv2.VideoWriter_fourcc(*'MJPG'),  # 格式
                      30,   # fps
                      (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) , int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                      )

    i = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = reco.recognition(frame)
        frame = reco.draw(frame, results)
        if saveresvideo:
            out.write(frame)
        cv2.imshow("", frame)
        # cv2.imwrite('res/{}.png'.format(str(i).zfill(6)), frame)
        i += 1
        cv2.waitKey(1)
        # for result in results:
        #     print("身份：{}".format(result['user_name']))
        #     print('分数: {}'.format(result['score']))
        #     print('框坐标：{}'.format(result["bbox"]))
        #     print('关键点：{}'.format(result["kps"]))
        # print()


    if saveresvideo:
        out.release()
    cap.release()


