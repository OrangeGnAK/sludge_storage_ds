import torch
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import os
import json
import cv2
import numpy as np

def create_writer(experiment_name: str,
                  model_name: str,
                  extra = None):
    """Creates a torch.utils.tensorboard.writer.SummaryWriter() instance saving to a specific log_dir.

    log_dir is a combination of runs/timestamp/experiment_name/model_name/extra.

    Where timestamp is the current date in YYYY-MM-DD format.

    Args:
        experiment_name (str): Name of experiment.
        model_name (str): Name of model.
        extra (str, optional): Anything extra to add to the directory. Defaults to None.

    Returns:
        torch.utils.tensorboard.writer.SummaryWriter(): Instance of a writer saving to log_dir.

    Example usage:
        # Create a writer saving to "runs/2022-06-04/data_10_percent/effnetb2/5_epochs/"
        writer = create_writer(experiment_name="data_10_percent",
                               model_name="effnetb2",
                               extra="5_epochs")
        # The above is the same as:
        writer = SummaryWriter(log_dir="runs/2022-06-04/data_10_percent/effnetb2/5_epochs/")
    """

    # Get timestamp of current date (all experiments on certain day live in same folder)
    # timestamp = datetime.now().strftime("%Y-%m-%d") # returns current date in YYYY-MM-DD format

    if extra:
        # Create log directory path
        log_dir = os.path.join("runs", experiment_name, model_name, extra)
    else:
        log_dir = os.path.join("runs", experiment_name, model_name)

    print(f"[INFO] Created SummaryWriter, saving to: {log_dir}...")
    return SummaryWriter(log_dir=log_dir)



def annotations_is_valid(root_dir):

    is_valid = True

    path_json = os.path.join(root_dir, "json_annotations") 
    path_grayscale = os.path.join(root_dir, "annotations") 

    list_json = os.listdir(path_json)
    list_grayscale = os.listdir(path_grayscale)

    if (len(list_json) > len(list_grayscale)):
        is_valid = False

    return is_valid


def create_annotations(root_dir):

    path_json = os.path.join(root_dir, "json_annotations") 
    path_grayscale = os.path.join(root_dir, "annotations") 

    list_json = [s[:-5] for s in os.listdir(path_json)]
    
    # n_json = len(list_json)

    list_grayscale = [s[:-4] for s in os.listdir(path_grayscale)]
    # n_grayscale = len(list_grayscale)

    list_of_annot_to_create = []

    for json_an in list_json:
        if (json_an not in list_grayscale):
            list_of_annot_to_create.append(json_an)

    for files in list_of_annot_to_create:

        with open(os.path.join(path_json, files + ".json"), 'r') as file:
            annot_data = json.load(file)

        poly_heap   = []
        poly_target = []
        poly_water  = []

        for dic in annot_data["shapes"]:
          if (dic["label"] == "water"):
              poly_water.append(dic["points"])
          elif (dic["label"] == "target"):
              poly_target.append(dic["points"])
          else:
              poly_heap.append(dic["points"])


        shape = (2160,3840)
        mask = np.zeros(shape, dtype=np.int8)

        if (len(poly_heap)):
            mask = cv2.fillPoly(mask, [np.array(poly_heap[0], dtype=np.int32)], 1)
        if (len(poly_target)):
            mask = cv2.fillPoly(mask, [np.array(poly_target[0], dtype=np.int32)], 2)

        for p in poly_water:
            mask = cv2.fillPoly(mask, [np.array(p, dtype=np.int32)], 3)

        cv2.imwrite(os.path.join(path_grayscale, files + ".png"), mask)
    
    print("Missing annotations are created succefully")

