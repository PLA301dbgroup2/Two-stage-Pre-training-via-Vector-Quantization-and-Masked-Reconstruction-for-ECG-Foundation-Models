
import torch
import torch.nn as nn


class RelativePositionBias1D(nn.Module):
    def __init__(self, window_size, num_heads):
        super().__init__()
        self.window_size = window_size
        self.num_relative_distance = 2 * window_size - 1  # 1D信号的相对位置范围
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(self.num_relative_distance, num_heads))  # 2*W-1, nH

        # 获取窗口内每个token之间的相对位置索引
        coords = torch.arange(window_size)
        relative_coords = coords[:, None] - coords[None, :]  # W, W
        relative_coords += window_size - 1  # 偏移以从0开始
        self.register_buffer("relative_position_index", relative_coords)

        # 初始化参数（可以使用trunc_normal_进行初始化）
        # trunc_normal_(self.relative_position_bias_table, std=.02)

    def forward(self):
        # 获取相对位置偏置
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)].view(
                self.window_size, self.window_size, -1)  # W, W, nH
        return relative_position_bias.permute(2, 0, 1).contiguous()  # nH, W, W

import torch
import torch.nn as nn
import torch.nn.functional as F

class RelativePositionBias1D2(nn.Module):
    def __init__(self, window_size, num_heads):
        super().__init__()
        self.window_size = window_size  # window_size is an int for 1D data
        self.num_heads = num_heads
        self.num_relative_distance = 2 * window_size - 1 + 3

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(self.num_relative_distance, num_heads))  # 2*Wh-1, nH
        # cls to token & token to cls & cls to cls

        # get pair-wise relative position index for each token inside the window
        coords = torch.arange(window_size)  # for 1D data
        relative_coords = coords[:, None] - coords[None, :]  # Wh, Wh
        relative_coords += window_size - 1  # shift to start from 0
        relative_position_index = torch.zeros(size=(window_size + 1, ) * 2, dtype=relative_coords.dtype)
        relative_position_index[1:, 1:] = relative_coords
        relative_position_index[0, 0:] = self.num_relative_distance - 3
        relative_position_index[0:, 0] = self.num_relative_distance - 2
        relative_position_index[0, 0] = self.num_relative_distance - 1

        self.register_buffer("relative_position_index", relative_position_index)

    def forward(self):
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size + 1, self.window_size + 1, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        return relative_position_bias





class RelativePositionBias(nn.Module):

    def __init__(self, window_size, num_heads):
        super().__init__()
        self.window_size = window_size
        self.num_relative_distance = (2 * window_size[0] - 1) * (2 * window_size[1] - 1) + 3
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(self.num_relative_distance, num_heads))  # 2*Wh-1 * 2*Ww-1, nH
        # cls to token & token 2 cls & cls to cls

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(window_size[0])
        coords_w = torch.arange(window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1
        relative_position_index = \
            torch.zeros(size=(window_size[0] * window_size[1] + 1,) * 2, dtype=relative_coords.dtype)
        relative_position_index[1:, 1:] = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        relative_position_index[0, 0:] = self.num_relative_distance - 3
        relative_position_index[0:, 0] = self.num_relative_distance - 2
        relative_position_index[0, 0] = self.num_relative_distance - 1

        self.register_buffer("relative_position_index", relative_position_index)

        # trunc_normal_(self.relative_position_bias_table, std=.02)

    def forward(self):
        relative_position_bias = \
            self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1] + 1,
                self.window_size[0] * self.window_size[1] + 1, -1)  # Wh*Ww,Wh*Ww,nH
        return relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww

# 示例用法
window_size = 64  # 例如，1D数据的窗口大小
num_heads = 8
relative_position_bias = RelativePositionBias1D2(window_size, num_heads)
print(relative_position_bias().shape)



import torch

def main(opts, ds_init):
    # Load the model
    model = get_model_function()  # Replace with your model loading function
    
    # Load the state dictionary from checkpoint
    checkpoint_path = opts.fine_tuned_model_path
    state_dict = torch.load(checkpoint_path, map_location='cpu')
    
    # Check for the specific key 'blocks.0.attn.relative_position_bias_table'
    if 'blocks.0.attn.relative_position_bias_table' in state_dict:
        dst_num_pos, _ = state_dict['blocks.0.attn.relative_position_bias_table'].size()
    else:
        print("Key 'blocks.0.attn.relative_position_bias_table' not found in state dictionary.")
        # Handle the missing key case here if necessary
    
    # Load the state dictionary into the model
    model.load_state_dict(state_dict, strict=False)
    
    # Continue with the rest of the main function
    # ...

if __name__ == "__main__":
    opts = parse_opts_function()  # Replace with your options parsing function
    ds_init = initialize_datasets_function()  # Replace with your dataset initialization function
    main(opts, ds_init)
