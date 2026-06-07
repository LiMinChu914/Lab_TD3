from td3_agent_CarRacing import CarRacingTD3Agent

if __name__ == '__main__':
	# my hyperparameters, you can change it as you like
	config = {
		"gpu": True,
		"training_steps": 1e8,
		"gamma": 0.99,
		"tau": 0.005,
		"batch_size": 64,
		"warmup_steps": 1000,
		"total_episode": 100000,
		"lra": 4.5e-5,
		"lrc": 4.5e-5,
		"replay_buffer_capacity": 10000,
		"logdir": 'log/CarRacing/',
		"update_freq": 2,
		"eval_interval": 10,
		"eval_episode": 5,
		
		"noise_clip": 0.5,
	}
	agent = CarRacingTD3Agent(config)
	agent.load_and_evaluate('/home/limin-chu/program/rl_lab/lab4/code/log/CarRacing/td3_ver1/model_1067237_867.pth')
	#agent.train()


