
from humanoid.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO
class chiwuc2Cfg(LeggedRobotCfg):

    class env(LeggedRobotCfg.env):
        # change the observation dim
        frame_stack = 15                                                      
        c_frame_stack = 3                                                     
        num_single_obs = 34                                                    
        num_observations = int(frame_stack * num_single_obs)                  
        single_num_privileged_obs = 46#52                                        
        num_privileged_obs = int(c_frame_stack * single_num_privileged_obs)   
        num_actions = 8#10                                                     
        num_envs = 4096                                                      
        episode_length_s = 24                                                 
        use_ref_actions = False                                               

        test = False                  

    # 安全配置类（定义机器人安全运行的阈值参数）
    class safety:
        # 安全系数（用于限制机器人运动范围）
        pos_limit = 0.9                   
        vel_limit = 0.9                   
        torque_limit = 0.85               

    # 定义机器人资产配置类（继承自基础腿式机器人配置）
    class asset(LeggedRobotCfg.asset):

        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/cw_jz_2/urdf/cw_jz_2.urdf'
        name =   "robot"     
        foot_name = "jz"          
        knee_name = "kenn"        

        terminate_after_contacts_on = ["base","kenn", "hip"]        
        penalize_contacts_on = ["kenn", "hip"]        
        self_collisions = 0                           
        flip_visual_attachments = False               
        replace_cylinder_with_capsule = False        
        fix_base_link = False                        


    # 地形配置类（继承基础地形配置）
    class terrain(LeggedRobotCfg.terrain):
        mesh_type = 'plane'                      
        #mesh_type = 'trimesh'                      
        
        curriculum = False                       
        # 仅适用于崎岖地形：
        measure_heights = False                  
        static_friction = 0.6                    
        dynamic_friction = 0.6                   
        terrain_length = 8.                       
        terrain_width = 8.                        
        num_rows = 20                            
        num_cols = 20                            
        max_init_terrain_level = 10               
        
        terrain_proportions = [0.2, 0.2, 0.4, 0.1, 0.1, 0, 0] 
        restitution = 0.                         

    # 噪声配置类
    class noise:
        add_noise = True                           
        noise_level = 1.                          
        # 噪声参数比例配置类
        class noise_scales:
            dof_pos = 0.05                         
            dof_vel = 1.5                          
            ang_vel = 0.3                          
            lin_vel = 0.05                         
            quat = 0.05                            
            height_measurements = 0.1              

    # 机器人初始状态配置类
    class init_state(LeggedRobotCfg.init_state):                    
        pos = [0.0, 0.0, 0.71] 
        # 关节电机初始角度
        default_joint_angles = {  # = target angles [rad] when action = 0.0  
            'left_hip_pitch_joint': -0.4,
            'left_hip_roll_joint': 0.0,
            'left_kenn_joint': -0.8,
            'left_jz_joint': -0.4,
            'right_hip_pitch_joint': 0.4,
            'right_hip_roll_joint': 0.0,
            'right_kenn_joint': 0.8,
            'right_jz_joint': 0.4,
        }


    # 控制配置类
    class control(LeggedRobotCfg.control):
        # PD控制器参数配置（单位：N·m/rad 和 N·m·s/rad）
        stiffness = {
            "left_hip_pitch_joint": 9,
            "left_hip_roll_joint": 9,
            "left_kenn_joint": 9,
            "left_jz_joint": 4,
            "right_hip_pitch_joint": 9,
            "right_hip_roll_joint": 9,
            "right_kenn_joint": 9,
            "right_jz_joint": 4,

        }  # [N*m/rad]
        damping = {
            "left_hip_pitch_joint": 0.5,
            "left_hip_roll_joint": 0.5,
            "left_kenn_joint": 0.5,
            "left_jz_joint": 0.2,
            "right_hip_pitch_joint": 0.5,
            "right_hip_roll_joint": 0.5,
            "right_kenn_joint": 0.5,
            "right_jz_joint": 0.2,
        }  # [N*m*s/rad]

        action_scale = 0.25                               
        decimation = 10                                  
    # 仿真配置类
    class sim(LeggedRobotCfg.sim):
        dt = 0.001  # 1000 Hz                             
       
        substeps = 1  # 2                                 
        up_axis = 1  # 0 is y, 1 is z                     

        # PhysX物理引擎配置类
        class physx(LeggedRobotCfg.sim.physx):
            num_threads = 10                              
            solver_type = 1  # 0: pgs, 1: tgs             
            num_position_iterations = 4                   
            num_velocity_iterations = 0                   
            contact_offset = 0.01  # [m]                 
            rest_offset = 0.0   # [m]                     
            bounce_threshold_velocity = 0.1  # [m/s]     
            max_depenetration_velocity = 1.0              
            max_gpu_contact_pairs = 2**23  # 2**24 -> needed for 8000 envs and more  
            default_buffer_size_multiplier = 5            
            # 0: never, 1: last sub-step, 2: all sub-steps (default=2)
            contact_collection = 2                        

    # 域随机化配置类（用于增强强化学习的泛化能力）
    class domain_rand:
        push_robots = True                         
        push_interval_s = 7                        
        max_push_vel_xy = 0.5                     
        max_push_ang_vel = 0.3                     
        disturbance = False                       
        disturbance_range = [-10.0, 10.0]         
        disturbance_interval = 3                   
        dynamic_randomization = 0.02              
        
        randomize_friction = True                
        friction_range = [0.5, 1.5]
        randomize_base_mass = True                
        added_mass_range = [-0.4, 0.4] #[-5., 5.]
        randomize_all_com = False                 
        rd_com_range = [-0.03, 0.03]
        randomize_base_com = True                
        added_com_range = [-0.03, 0.03]#[-0.10, 0.10]
        randomize_Kp_factor = True             
        Kp_factor_range = [0.8, 1.2]
        randomize_Kd_factor = True               
        Kd_factor_range = [0.8, 1.2]
        randomize_motor_strength = True          
        motor_strength_range = [0.9, 1.1]
        randomize_motor_offset = True       
        motor_offset_range = [-0.035, 0.035]

    # 机器人控制命令配置类
    class commands(LeggedRobotCfg.commands):
        # Vers: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        num_commands = 4                          
        resampling_time = 8.                       
        heading_command = False     

        # 命令参数取值范围配置类
        class ranges:
            
            # 正常动态行走训练模式
            lin_vel_x = [-0.6, 0.6] 
            lin_vel_y = [-0.5, 0.5]  
            ang_vel_yaw = [-1, 1] 
            heading = [0., 0.]

    # 奖励函数配置类
    class rewards:
        base_height_target = 0.68 
        min_dist = 0.13                                        
        max_dist = 0.45                                        
        target_joint_pos_scale = 0.12    # rad                 
        target_feet_height = 0.015 #0.03                        
        cycle_time = 0.6                                      
        target_air_time = 0.3                                 
        stand_still = True                                     
        run = False                                           
        only_positive_rewards = True                           
        # tracking reward = exp(error*sigma) 
        tracking_sigma = 0.5                                   
        max_contact_force = 20                               

        # 奖励/惩罚系数配置类（用于强化学习奖励函数设计）
        class scales:
            feet_contact = 1.2                              
            no_fly = 1.                                      
            feet_contact_time = 0.                           
            feet_height =  1.                                
            feet_air_time = 1.                              
            foot_slip = -0.05                               
            feet_contact_forces = -0.01                     
            # vel tracking
            tracking_lin_vel = 2.                            
            tracking_ang_vel = 1.                      
            vel_mismatch_exp = 0.5  
            low_speed = 0.2                                 
            track_vel_hard = 0.5                             
            hip_pos = 0.5                            
            default_joint_pos = -0.01              
            joint_regularization = 0.0             
            ankle_regularization = 0.1              
            orientation = 1.                        
            base_height = 0.5                 
            base_acc = 0.2                         
            foot_mirror_up = -1.                       
            action_smoothness = -0.001         
            torques = -1e-5                        
            dof_vel = -1e-5                         
            dof_acc = -1e-7                         
            collision = -1.                        

    # 数据归一化配置类（用于标准化输入输出数据）
    class normalization:
        class obs_scales:
            lin_vel = 2.                   
            ang_vel = 1.                   
            dof_pos = 1.                  
            dof_vel = 0.05                
            quat = 1.                     
            height_measurements = 5.0     
        clip_observations = 4.            
        clip_actions = 4.                  

# PPO算法配置类
class chiwuc2CfgPPO(LeggedRobotCfgPPO):
    seed = 5                                        
    runner_class_name = 'OnPolicyRunner'           
    class policy:
        init_noise_std = 1.0                       
        actor_hidden_dims = [512, 256, 128]         
        critic_hidden_dims = [768, 256, 128]        

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.005                        
        learning_rate = 1e-5                        
        num_learning_epochs = 2                     
        gamma = 0.995                               
        lam = 0.9                                   
        num_mini_batches = 4                        

    class runner:
        policy_class_name = 'ActorCritic'               
        algorithm_class_name = 'PPO'                     
        num_steps_per_env = 50                           
        max_iterations = 3000                           

        save_interval = 50                              
        experiment_name = 'chiwuc2'                      
        run_name = ''                                    

        resume = False                                    
        load_run = -1  # -1 = last run                    
        checkpoint = -1  # -1 = last saved model          
        resume_path = None                               


