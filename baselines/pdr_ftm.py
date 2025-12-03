"""
PDR-FTM: Priority Dispatching Rule with Fixed Threshold Maintenance
Baseline heuristic method for comparison
"""

import numpy as np
from typing import Tuple
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.fjsp_env import FJSPEnvironment


class PDRFTM:
    """
    PDR-FTM Baseline Method
    
    Scheduling: Minimum Slack Time (MST) rule
    - Priority = (due_date - current_time - remaining_processing_time)
    - Select job with smallest slack time
    - Assign to machine with shortest processing time
    
    Maintenance: Fixed Threshold
    - PM: When degradation > 0.6
    - OM: When idle and degradation > 0.5
    """
    
    def __init__(self, pm_threshold: float = 0.6, om_threshold: float = 0.5):
        """
        Initialize PDR-FTM
        
        Args:
            pm_threshold: Threshold for preventive maintenance
            om_threshold: Threshold for opportunistic maintenance
        """
        self.pm_threshold = pm_threshold
        self.om_threshold = om_threshold
    
    def select_action(self, env: FJSPEnvironment) -> int:
        """
        Select action using PDR-FTM heuristic
        
        Args:
            env: FJSP environment instance
            
        Returns:
            Action index
        """
        # 1. Check for urgent maintenance (PM threshold exceeded)
        for machine in env.machines:
            if (machine.is_available and machine.current_job is None and
                machine.degradation_state >= self.pm_threshold):
                # Perform PM
                return self._encode_maintenance_action(env, machine.machine_id)
        
        # 2. Try to schedule a job
        schedulable_jobs = env._get_schedulable_jobs()
        
        if schedulable_jobs:
            # Select job with minimum slack time
            best_job = None
            min_slack = float('inf')
            
            for job in schedulable_jobs:
                slack = job.calculate_slack_time(env.current_time)
                if slack < min_slack:
                    min_slack = slack
                    best_job = job
            
            if best_job:
                # Select machine with shortest processing time
                eligible_machines = best_job.get_eligible_machines()
                best_machine = None
                min_time = float('inf')
                
                for machine_id in eligible_machines:
                    machine = env.machines[machine_id]
                    if machine.is_available and machine.current_job is None:
                        proc_time = best_job.get_processing_time(machine_id)
                        if proc_time < min_time:
                            min_time = proc_time
                            best_machine = machine_id
                
                if best_machine is not None:
                    job_idx = schedulable_jobs.index(best_job)
                    return job_idx * env.num_machines + best_machine
        
        # 3. Consider opportunistic maintenance
        for machine in env.machines:
            if (machine.is_available and machine.current_job is None and
                machine.degradation_state >= self.om_threshold):
                # Perform OM if no urgent jobs
                if not schedulable_jobs or min_slack > 10:  # Some buffer time
                    return self._encode_maintenance_action(env, machine.machine_id)
        
        # 4. Idle (no valid action)
        return 0
    
    def _encode_maintenance_action(self, env: FJSPEnvironment, machine_id: int) -> int:
        """Encode maintenance action"""
        schedulable_jobs = env._get_schedulable_jobs()
        maintainable_machines = env._get_maintainable_machines()
        
        offset = len(schedulable_jobs) * env.num_machines
        
        if machine_id in maintainable_machines:
            idx = maintainable_machines.index(machine_id)
            return offset + idx
        
        return 0


def test_pdr_ftm(config_path: str, scenario: str = 'medium', num_episodes: int = 30):
    """
    Test PDR-FTM baseline
    
    Args:
        config_path: Path to configuration file
        scenario: Scenario to test
        num_episodes: Number of test episodes
    """
    import yaml
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize environment
    env_config = config['environment'][scenario].copy()
    env_config['costs'] = config['costs']
    env_config['degradation'] = config['degradation']
    env = FJSPEnvironment(env_config)
    
    # Initialize PDR-FTM
    pdr_ftm = PDRFTM(
        pm_threshold=config['degradation']['pm_threshold'],
        om_threshold=config['degradation']['om_threshold']
    )
    
    print(f"Testing PDR-FTM on {scenario} scenario")
    
    all_metrics = []
    
    for episode in range(num_episodes):
        state = env.reset()
        done = False
        step = 0
        max_steps = config['training']['max_steps_per_episode']
        
        while not done and step < max_steps:
            # Select action using PDR-FTM
            action = pdr_ftm.select_action(env)
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            step += 1
        
        # Get metrics
        metrics = env.get_metrics()
        all_metrics.append(metrics)
        
        print(f"Episode {episode + 1}/{num_episodes}: "
              f"Profit={metrics['total_profit']:.2f}, "
              f"Jobs={metrics['num_completed_jobs']}")
    
    # Calculate statistics
    results = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics]
        results[key] = {
            'mean': np.mean(values),
            'std': np.std(values)
        }
    
    print("\n" + "="*80)
    print("PDR-FTM RESULTS")
    print("="*80)
    print(f"Total Profit: {results['total_profit']['mean']:.2f} ± {results['total_profit']['std']:.2f}")
    print(f"Completed Jobs: {results['num_completed_jobs']['mean']:.1f}")
    print(f"On-time Rate: {results['on_time_delivery_rate']['mean']:.2%}")
    print(f"Failure Rate: {results['failure_rate']['mean']:.4f}")
    print("="*80)
    
    return results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Test PDR-FTM baseline')
    parser.add_argument('--config', type=str, default='../config/config.yaml')
    parser.add_argument('--scenario', type=str, default='medium',
                       choices=['small', 'medium', 'large'])
    parser.add_argument('--episodes', type=int, default=30)
    
    args = parser.parse_args()
    
    test_pdr_ftm(args.config, args.scenario, args.episodes)
