import os
import json
import torch
import numpy as np

MAX_HEADING = 180.0
MIN_HEADING = -180.0
MAX_RANGE = 134.5
MIN_RANGE = -134.5

def do_normalize(heading_num, range_num):
    heading_num = (heading_num - MIN_HEADING) / (MAX_HEADING - MIN_HEADING)
    range_num = (range_num - MIN_RANGE) / (MAX_RANGE - MIN_RANGE)
    return heading_num, range_num

def do_denormalize(heading_num, range_num):
    heading_num = heading_num * (MAX_HEADING - MIN_HEADING) + MIN_HEADING
    range_num = range_num * (MAX_RANGE - MIN_RANGE) + MIN_RANGE
    return heading_num, range_num

dataset_type = 'train'
#dataset_type = 'test_seen'
#dataset_type = 'test_unseen'

tour_dir = '/home/yaxuan/datasets/project1/{}/'.format(dataset_type)
output_path = '/home/yaxuan/project1/ControlNet/datasets/{}.json'.format(dataset_type)

max_heading = -100.0
min_heading = 100.0

max_range = -100.0
min_range = 100.0

with open(output_path, 'w') as f:
    for json_dir in os.listdir(tour_dir):
        now_dir = tour_dir + json_dir + '/'
        for json_path in os.listdir(now_dir):
            now_path = now_dir + json_path
            with open(now_path, 'r') as f_json:
                now_json = json.load(f_json)
            
            heading_num = now_json['heading_num']
            range_num = now_json["range_num"]

            max_heading = max(max_heading, heading_num)
            min_heading = min(min_heading, heading_num)

            max_range = max(max_range, range_num)
            min_range = min(min_range, range_num)

            heading_num = (heading_num - MIN_RANGE) / (MAX_RANGE - MIN_RANGE)
            range_num = (range_num - MIN_RANGE) / (MAX_RANGE - MIN_RANGE)

            output_json = {'source': now_json['image_a'], 'target': now_json['image_b'], 'heading_num': heading_num, 'range_num': range_num}

            f.write(json.dumps(output_json) + '\n')

print(max_heading, min_heading, max_range, min_range)