#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from torchvision import transforms
transformations = transforms.Compose([transforms.Resize(224),
                  transforms.CenterCrop(224), transforms.ToTensor(),
                  transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


LABELDICT = {0: "Anger",1: "Contempt",2: "Disgust",3: "Fear",4: "Happy",5: "Neural",6: "Sad",7: "Surprise"}