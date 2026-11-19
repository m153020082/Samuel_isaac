
import os
import sys
sys.path.append('/home/cw/chiwu_c2_gym')

import time
import cv2
import numpy as np
from isaacgym import gymapi



from humanoid import LEGGED_GYM_ROOT_DIR

# import isaacgym
from humanoid.envs import *
from humanoid.utils import  get_args, export_policy_as_jit, task_registry, Logger
from isaacgym.torch_utils import *

import torch
from tqdm import tqdm
from datetime import datetime


def play(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)       
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 1)              
    env_cfg.sim.max_gpu_contact_pairs = 2**10                        


    #env_cfg.terrain.mesh_type = 'trimesh'
    env_cfg.terrain.mesh_type = 'plane'                               
    env_cfg.terrain.num_rows = 5                                      
    env_cfg.terrain.num_cols = 5                                      
    env_cfg.terrain.curriculum = False                                
    env_cfg.terrain.max_init_terrain_level = 5                        

    env_cfg.noise.add_noise = False 
    env_cfg.domain_rand.push_robots = False                    
    env_cfg.domain_rand.joint_angle_noise = 0.                        
    env_cfg.noise.curriculum = False                                 
    env_cfg.noise.noise_level = 0.5                                 

    env_cfg.env.test = True                                 

 
    train_cfg.seed = 123145                                                      
    print("train_cfg.runner_class_name:", train_cfg.runner_class_name)           


    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)  
    env.set_camera(env_cfg.viewer.pos, env_cfg.viewer.lookat)                     
    obs = env.get_observations()                                                 

    train_cfg.runner.resume = True                                                                                                    
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = ppo_runner.get_inference_policy(device=env.device)                  
    
    # 模型导出阶段
    # 判断是否导出策略为可部署的JIT格式
    if EXPORT_POLICY:
        path = os.path.join(LEGGED_GYM_ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'policies')
        export_policy_as_jit(ppo_runner.alg.actor_critic, path)
        print('Exported policy as jit script to: ', path)


    stop_state_log = 4600 
    for i in tqdm(range(stop_state_log)):

        actions = policy(obs.detach()) # * 0.
        
        if FIX_COMMAND:
            env.commands[:, 0] = 0.4
            env.commands[:, 1] = 0.
            env.commands[:, 2] = 0.
            env.commands[:, 3] = 0.

        obs, critic_obs, rews, dones, infos = env.step(actions.detach())


if __name__ == '__main__':
    EXPORT_POLICY = True
    RENDER = True                           
    FIX_COMMAND = True
    args = get_args()
    play(args)



#---------------代码安装--------------
# cd chiwu_c2_gym/
# pip install -e .

#---------------切换路径--------------
# cd chiwu_c2_gym/humanoid/scripts/

#---------------训练与验证------------
# 训练：python train.py --task=chiwuc2 --num_envs 4096
# 验证：python play.py --task=chiwuc2  --num_envs 1  
