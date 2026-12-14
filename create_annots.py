import utils
import os


cur_dir = os.getcwd()

train_dir = os.path.join(cur_dir, "data", "train")


utils.create_annotations(train_dir)

print("-----------\nDone\n-----------")

