import torch
from torch.autograd import Variable
import numpy as np
import os
import time
import hashlib
import glob
import torch.nn as nn
from einops import rearrange, repeat

class AccumLoss(object):
    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val
        self.count += n
        self.avg = self.sum / self.count


def get_varialbe(split, target):
    num = len(target)
    var = []
    if split == 'train':
        for i in range(num):
            temp = Variable(target[i], requires_grad=False).contiguous().type(torch.cuda.FloatTensor)
            var.append(temp)
    else:
        for i in range(num):
            temp = Variable(target[i]).contiguous().cuda().type(torch.cuda.FloatTensor)
            var.append(temp)
    return var


def print_error(data_type, action_error_sum, is_train):
    mean_error_p1, mean_error_p2, pck, auc = 0, 0, 0, 0
    mean_error_p1, mean_error_p2, pck, auc = print_error_action(action_error_sum, is_train, data_type)

    return mean_error_p1, mean_error_p2, pck, auc

def print_error_action(action_error_sum, is_train, data_type):
    mean_error_each = {'p1': 0.0, 'p2': 0.0, 'pck': 0.0, 'auc': 0.0}
    mean_error_all  = {'p1': AccumLoss(), 'p2': AccumLoss(), 'pck': AccumLoss(), 'auc': AccumLoss()}

    if not is_train:
        if data_type.startswith('3dhp'):
            print("{0:=^12} {1:=^10} {2:=^8} {3:=^8} {4:=^8}".format("Action", "p#1 mm", "p#2 mm", "PCK", "AUC"))
        else:
            print("{0:=^12} {1:=^10} {2:=^8}".format("Action", "p#1 mm", "p#2 mm"))

    for action, value in action_error_sum.items():
        if not is_train:
            print("{0:<12} ".format(action), end="")
            
        mean_error_each['p1'] = action_error_sum[action]['p1'].avg * 1000.0
        mean_error_all['p1'].update(mean_error_each['p1'], 1)

        mean_error_each['p2'] = action_error_sum[action]['p2'].avg * 1000.0
        mean_error_all['p2'].update(mean_error_each['p2'], 1)

        mean_error_each['pck'] = action_error_sum[action]['pck'].avg * 100.0
        mean_error_all['pck'].update(mean_error_each['pck'], 1)

        mean_error_each['auc'] = action_error_sum[action]['auc'].avg * 100.0
        mean_error_all['auc'].update(mean_error_each['auc'], 1)

        if not is_train:
            if data_type.startswith('3dhp'):
                print("{0:>6.2f} {1:>10.2f} {2:>10.2f} {3:>10.2f}".format(
                    mean_error_each['p1'], mean_error_each['p2'], 
                    mean_error_each['pck'], mean_error_each['auc']))
            else:
                print("{0:>6.2f} {1:>10.2f}".format(mean_error_each['p1'], mean_error_each['p2']))

    if not is_train:
        if data_type.startswith('3dhp'):
            print("{0:<12} {1:>6.2f} {2:>10.2f} {3:>10.2f} {4:>10.2f}".format("Average", 
                mean_error_all['p1'].avg, mean_error_all['p2'].avg,
                mean_error_all['pck'].avg, mean_error_all['auc'].avg))
        else:
            print("{0:<12} {1:>6.2f} {2:>10.2f}".format("Average", mean_error_all['p1'].avg, \
                mean_error_all['p2'].avg))

    if data_type.startswith('3dhp'):
        return mean_error_all['p1'].avg, mean_error_all['p2'].avg,  \
                mean_error_all['pck'].avg, mean_error_all['auc'].avg
    else:
        return mean_error_all['p1'].avg, mean_error_all['p2'].avg, 0, 0


def save_model(args, epoch, mpjpe, model, model_name):
    os.makedirs(args.checkpoint, exist_ok=True)
    tag = '{}_{}'.format(epoch, int(round(mpjpe * 100)))
    save_path = os.path.join(args.checkpoint, '{}_{}.pth'.format(model_name, tag))
    torch.save(model.state_dict(), save_path)
    print('[SAVE] {} -> {}'.format(model_name, save_path))
    return save_path


def save_joint_checkpoint(args, epoch, mpjpe, model, model_refine, optimizer=None):
    os.makedirs(args.checkpoint, exist_ok=True)
    tag = '{}_{}'.format(epoch, int(round(mpjpe * 100)))
    save_path = os.path.join(args.checkpoint, 'joint_{}.pth.tar'.format(tag))
    checkpoint = {
        'epoch': epoch,
        'p1': float(mpjpe),
        'model': model.state_dict(),
        'refine': model_refine.state_dict()
    }
    if optimizer is not None:
        checkpoint['optimizer'] = optimizer.state_dict()
    torch.save(checkpoint, save_path)
    print('[SAVE] joint -> {}'.format(save_path))
    return save_path

def define_error_list(actions):
    error_sum = {}
    error_sum.update({actions[i]: 
        {'p1':AccumLoss(), 'p2':AccumLoss(), 'pck':AccumLoss(), 'auc':AccumLoss()} 
        for i in range(len(actions))})
    return error_sum




def deterministic_random(min_value, max_value, data):
    digest = hashlib.sha256(data.encode()).digest()
    raw_value = int.from_bytes(digest[:4], byteorder='little', signed=False)
    return int(raw_value / (2 ** 32 - 1) * (max_value - min_value)) + min_value


def define_actions( action ):
  actions = ["Directions","Discussion","Eating","Greeting",
           "Phoning","Photo","Posing","Purchases",
           "Sitting","SittingDown","Smoking","Waiting",
           "WalkDog","Walking","WalkTogether"]

  if action == "All" or action == "all" or action == '*':
    return actions

  if not action in actions:
    raise( ValueError, "Unrecognized action: %s" % action )

  return [action]
  

def define_actions_3dhp( action, train ):
  if train:
    actions = ["Seq1", "Seq2"]
  else:
    actions = ["Seq1"]

    return actions


def Load_model(args, model, model_refine=None):
    model_paths = glob.glob(os.path.join(args.previous_dir, 'model_*.pth'))
    if not model_paths:
        raise FileNotFoundError('No model_*.pth found in {}'.format(args.previous_dir))

    model_path = max(model_paths, key=os.path.getmtime)
    print('[LOAD MODEL]', model_path)
    pre_dict = torch.load(model_path, map_location='cpu')
    model.load_state_dict(pre_dict, strict=True)

    if args.refine_reload:
        tag = os.path.basename(model_path)[len('model_'):-len('.pth')]
        refine_path = os.path.join(args.previous_dir, 'refine_{}.pth'.format(tag))
        if not os.path.exists(refine_path):
            raise FileNotFoundError('Matching refine checkpoint not found: {}'.format(refine_path))
        print('[LOAD REFINE]', refine_path)
        pre_dict_refine = torch.load(refine_path, map_location='cpu')
        model_refine.load_state_dict(pre_dict_refine, strict=True)



