"""
Flexible Job Shop Scheduling Environment with Dynamic Maintenance
Main environment class implementing the MDP formulation
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from .machine import Machine
from .job import Job, generate_random_job
from .buffer import Buffer


class FJSPEnvironment:
    """
    Dynamic Flexible Job Shop Scheduling Environment
    
    Features:
    - Dynamic job arrivals (Poisson process)
    - Machine degradation and failures
    - Preventive and opportunistic maintenance
    - Multi-stage production with buffers
    - Dual-channel reward (short-term and long-term)
    """
    
    def __init__(self, config: dict):
        """
        Initialize FJSP environment
        
        Args:
            config: Configuration dictionary containing:
                - num_machines: Total number of machines
                - num_stages: Number of production stages
                - buffer_capacity: Capacity of each buffer
                - order_arrival_rate: λ for Poisson arrivals
                - simulation_time: Total simulation time
                - costs: Cost parameters dictionary
                - degradation: Degradation parameters
        """
        self.config = config
        
        # Environment parameters
        self.num_machines = config['num_machines']
        self.num_stages = config['num_stages']
        self.buffer_capacity = config['buffer_capacity']
        self.order_arrival_rate = config['order_arrival_rate']
        self.simulation_time = config['simulation_time']
        
        # Cost parameters
        self.costs = config['costs']
        
        # Degradation parameters
        self.deg_params = config['degradation']
        
        # Initialize machines
        self.machines: List[Machine] = []
        self._initialize_machines()
        
        # Initialize buffers (one before each stage)
        self.buffers: List[Buffer] = []
        for stage in range(self.num_stages):
            buffer = Buffer(
                buffer_id=stage,
                stage=stage,
                capacity=self.buffer_capacity
            )
            self.buffers.append(buffer)
        
        # Job management
        self.active_jobs: List[Job] = []
        self.completed_jobs: List[Job] = []
        self.next_job_id = 0
        
        # Time tracking
        self.current_time = 0.0
        self.next_arrival_time = 0.0
        
        # Statistics
        self.total_revenue = 0.0
        self.total_production_cost = 0.0
        self.total_maintenance_cost = 0.0
        self.total_delay_penalty = 0.0
        self.total_degradation_cost = 0.0
        self.total_failure_cost = 0.0
        
        # State and action spaces
        self.state_dim = self._calculate_state_dim()
        self.max_actions = self.num_machines * 2  # Schedule + maintenance actions
    
    def _initialize_machines(self):
        """Initialize machines distributed across stages"""
        machines_per_stage = self.num_machines // self.num_stages
        machine_id = 0
        
        for stage in range(self.num_stages):
            # Number of machines for this stage
            if stage < self.num_machines % self.num_stages:
                num_machines_stage = machines_per_stage + 1
            else:
                num_machines_stage = machines_per_stage
            
            for _ in range(num_machines_stage):
                # Random processing cost within range
                cost_range = self.costs['processing_cost_range']
                processing_cost = np.random.uniform(*cost_range)
                
                machine = Machine(
                    machine_id=machine_id,
                    stage=stage,
                    processing_cost=processing_cost,
                    degradation_rate=self.deg_params['degradation_rate'],
                    usage_factor=self.deg_params['usage_factor'],
                    failure_threshold=self.deg_params['failure_threshold'],
                    initial_degradation=self.deg_params['initial_state']
                )
                self.machines.append(machine)
                machine_id += 1
    
    def _calculate_state_dim(self) -> int:
        """Calculate dimension of state space"""
        # Batch features: assume max 5 active jobs visible
        max_visible_jobs = 5
        job_features = 8  # priority, remaining_ops, slack_time, etc.
        batch_dim = max_visible_jobs * job_features
        
        # Machine features
        machine_features = 9  # degradation, available, utilization, etc.
        machine_dim = self.num_machines * machine_features
        
        # Buffer features
        buffer_features = 8
        buffer_dim = self.num_stages * buffer_features
        
        # System features
        system_dim = 6  # current_time, total_load, num_delayed, etc.
        
        total_dim = batch_dim + machine_dim + buffer_dim + system_dim
        return total_dim
    
    def reset(self) -> np.ndarray:
        """
        Reset environment to initial state
        
        Returns:
            Initial state vector
        """
        # Reset time
        self.current_time = 0.0
        self.next_arrival_time = self._sample_next_arrival_time()
        
        # Reset machines
        for machine in self.machines:
            machine.reset(self.deg_params['initial_state'])
        
        # Reset buffers
        for buffer in self.buffers:
            buffer.reset()
        
        # Reset jobs
        self.active_jobs.clear()
        self.completed_jobs.clear()
        self.next_job_id = 0
        
        # Generate initial jobs
        for _ in range(3):  # Start with 3 jobs
            self._generate_new_job()
        
        # Reset statistics
        self.total_revenue = 0.0
        self.total_production_cost = 0.0
        self.total_maintenance_cost = 0.0
        self.total_delay_penalty = 0.0
        self.total_degradation_cost = 0.0
        self.total_failure_cost = 0.0
        
        return self._get_state()
    
    def _sample_next_arrival_time(self) -> float:
        """Sample next job arrival time using Poisson process"""
        inter_arrival_time = np.random.exponential(1.0 / self.order_arrival_rate)
        return self.current_time + inter_arrival_time
    
    def _generate_new_job(self):
        """Generate and add a new job to the system"""
        # Create machines_per_stage mapping
        machines_per_stage = {}
        for machine in self.machines:
            if machine.stage not in machines_per_stage:
                machines_per_stage[machine.stage] = []
            machines_per_stage[machine.stage].append(machine.machine_id)
        
        job = generate_random_job(
            job_id=self.next_job_id,
            current_time=self.current_time,
            num_stages=self.num_stages,
            machines_per_stage=machines_per_stage,
            price_range=self.costs['order_price_range'],
            processing_time_range=(5, 20),
            due_date_range=(50, 200)
        )
        
        self.active_jobs.append(job)
        self.next_job_id += 1
        
        # Add to first buffer
        self.buffers[0].add_job(job)
    
    def step(self, action: int) -> Tuple[np.ndarray, Tuple[float, float], bool, dict]:
        """
        Execute one step in the environment
        
        Args:
            action: Action index (job_idx * num_machines + machine_idx for scheduling,
                   or num_machines * num_jobs + machine_idx for maintenance)
            
        Returns:
            next_state: Next state vector
            reward: (short_term_reward, long_term_reward)
            done: Whether episode is finished
            info: Additional information dictionary
        """
        info = {}
        
        # Decode action
        action_type, job_idx, machine_idx = self._decode_action(action)
        
        # Execute action
        if action_type == 'schedule':
            self._execute_scheduling(job_idx, machine_idx, info)
        elif action_type == 'maintenance':
            self._execute_maintenance(machine_idx, info)
        else:
            info['action'] = 'idle'
        
        # Advance simulation time
        time_step = 1.0  # Fixed time step
        self._advance_time(time_step)
        
        # Check for new job arrivals
        while self.current_time >= self.next_arrival_time and self.current_time < self.simulation_time:
            self._generate_new_job()
            self.next_arrival_time = self._sample_next_arrival_time()
        
        # Calculate rewards
        short_term_reward = self._calculate_short_term_reward()
        long_term_reward = self._calculate_long_term_reward()
        
        # Check if episode is done
        done = self.current_time >= self.simulation_time
        
        # Get next state
        next_state = self._get_state()
        
        return next_state, (short_term_reward, long_term_reward), done, info
    
    def _decode_action(self, action: int) -> Tuple[str, int, int]:
        """
        Decode action index into action type and parameters
        
        Returns:
            (action_type, job_idx, machine_idx)
            action_type: 'schedule', 'maintenance', or 'idle'
        """
        # Get schedulable jobs
        schedulable_jobs = self._get_schedulable_jobs()
        num_schedulable = len(schedulable_jobs)
        
        # Get machines that can do maintenance
        maintainable_machines = self._get_maintainable_machines()
        num_maintainable = len(maintainable_machines)
        
        # Decode action
        if action < num_schedulable * self.num_machines:
            # Scheduling action
            job_idx = action // self.num_machines
            machine_idx = action % self.num_machines
            return 'schedule', job_idx, machine_idx
        elif action < num_schedulable * self.num_machines + num_maintainable:
            # Maintenance action
            maintenance_idx = action - num_schedulable * self.num_machines
            machine_idx = maintainable_machines[maintenance_idx]
            return 'maintenance', -1, machine_idx
        else:
            # Invalid or idle action
            return 'idle', -1, -1
    
    def _get_schedulable_jobs(self) -> List[Job]:
        """Get jobs that can be scheduled (in appropriate buffer, operation ready)"""
        schedulable = []
        for job in self.active_jobs:
            if not job.is_completed and job.current_operation is not None:
                # Check if job is in the correct buffer
                stage = job.current_stage
                if stage < self.num_stages and job in self.buffers[stage].jobs:
                    schedulable.append(job)
        return schedulable
    
    def _get_maintainable_machines(self) -> List[int]:
        """Get machines that are eligible for maintenance"""
        maintainable = []
        for machine in self.machines:
            if machine.is_available and machine.current_job is None:
                # Check degradation threshold for OM
                if machine.degradation_state >= self.deg_params['om_threshold']:
                    maintainable.append(machine.machine_id)
                # Always consider PM if above PM threshold
                elif machine.degradation_state >= self.deg_params['pm_threshold']:
                    maintainable.append(machine.machine_id)
        return maintainable
    
    def _execute_scheduling(self, job_idx: int, machine_idx: int, info: dict):
        """Execute a scheduling action"""
        schedulable_jobs = self._get_schedulable_jobs()
        
        if job_idx >= len(schedulable_jobs):
            info['action'] = 'invalid_job'
            return
        
        job = schedulable_jobs[job_idx]
        
        # Check if machine is valid for this job
        if machine_idx not in job.get_eligible_machines():
            info['action'] = 'invalid_machine'
            return
        
        machine = self.machines[machine_idx]
        
        if not machine.is_available or machine.current_job is not None:
            info['action'] = 'machine_busy'
            return
        
        # Assign job to machine
        processing_time = job.get_processing_time(machine_idx)
        machine.start_processing(job.job_id, processing_time)
        job.current_operation.assign_machine(machine_idx)
        job.current_operation.start_time = self.current_time
        
        # Remove from buffer
        stage = job.current_stage
        self.buffers[stage].remove_job(job)
        
        info['action'] = 'schedule'
        info['job_id'] = job.job_id
        info['machine_id'] = machine_idx
        info['processing_time'] = processing_time
    
    def _execute_maintenance(self, machine_idx: int, info: dict):
        """Execute a maintenance action"""
        machine = self.machines[machine_idx]
        
        if not machine.is_available or machine.current_job is not None:
            info['action'] = 'cannot_maintain'
            return
        
        # Determine maintenance type
        if machine.degradation_state >= self.deg_params['pm_threshold']:
            maintenance_type = 'PM'
            cost = self.costs['pm_cost']
        else:
            maintenance_type = 'OM'
            cost = self.costs['om_cost']
        
        # Perform maintenance
        duration = machine.perform_maintenance(
            maintenance_type=maintenance_type,
            current_time=self.current_time,
            pm_recovery=self.costs['pm_recovery_rate'],
            om_recovery=self.costs['om_recovery_rate']
        )
        
        self.total_maintenance_cost += cost
        
        info['action'] = 'maintenance'
        info['machine_id'] = machine_idx
        info['maintenance_type'] = maintenance_type
        info['cost'] = cost
        info['duration'] = duration
    
    def _advance_time(self, time_step: float):
        """Advance simulation time and update all entities"""
        self.current_time += time_step
        
        for machine in self.machines:
            # Update machine
            completed_job_id = machine.update(time_step)
            
            if completed_job_id is not None:
                # Job operation completed
                job = next((j for j in self.active_jobs if j.job_id == completed_job_id), None)
                if job:
                    job.complete_current_operation(self.current_time)
                    
                    # Add production cost
                    op = job.operations[job.current_op_idx - 1]
                    proc_time = op.actual_processing_time
                    proc_cost = machine.processing_cost * proc_time
                    self.total_production_cost += proc_cost
                    
                    if job.is_completed:
                        # Job completely finished
                        self.completed_jobs.append(job)
                        self.active_jobs.remove(job)
                        
                        # Add revenue
                        self.total_revenue += job.price
                        
                        # Check for delay penalty
                        if job.is_delayed:
                            penalty = job.calculate_delay_penalty(self.costs['delay_penalty_coef'])
                            self.total_delay_penalty += penalty
                    else:
                        # Move to next buffer
                        next_stage = job.current_stage
                        self.buffers[next_stage].add_job(job)
            
            # Check for machine failure
            if machine.check_failure():
                # Perform emergency repair
                repair_time = machine.perform_emergency_repair(self.current_time)
                repair_cost = self.costs['emergency_cost']
                failure_loss = self.costs['failure_base_cost'] + self.costs['failure_time_cost'] * repair_time
                
                self.total_maintenance_cost += repair_cost
                self.total_failure_cost += failure_loss
        
        # Update holding costs
        for buffer in self.buffers:
            holding_cost = self.costs['holding_cost'] * buffer.occupancy * time_step
            self.total_production_cost += holding_cost
    
    def _calculate_short_term_reward(self) -> float:
        """
        Calculate short-term reward (immediate production efficiency)
        R_s = R_order - C_prod - C_hold - P_delay
        """
        # Recent revenue (jobs completed in last time step)
        recent_revenue = 0.0
        recent_completed = [j for j in self.completed_jobs if abs(j.completion_time - self.current_time) < 1.1]
        for job in recent_completed:
            recent_revenue += job.price
        
        # Recent production cost (approximate)
        recent_prod_cost = 0.0
        for machine in self.machines:
            if machine.current_job is not None:
                recent_prod_cost += machine.processing_cost
        
        # Recent holding cost
        recent_hold_cost = 0.0
        for buffer in self.buffers:
            recent_hold_cost += self.costs['holding_cost'] * buffer.occupancy
        
        # Recent delay penalty
        recent_delay = 0.0
        for job in recent_completed:
            if job.is_delayed:
                recent_delay += job.calculate_delay_penalty(self.costs['delay_penalty_coef'])
        
        reward = recent_revenue - recent_prod_cost - recent_hold_cost - recent_delay
        
        return reward
    
    def _calculate_long_term_reward(self) -> float:
        """
        Calculate long-term reward (equipment health)
        R_l = -C_deg - C_failure + B_maintenance
        """
        # Degradation cost
        deg_cost = 0.0
        for machine in self.machines:
            deg_cost += self.costs['degradation_cost_coef'] * (machine.degradation_state ** 2)
        
        # Potential failure loss (weighted by probability)
        failure_risk = 0.0
        for machine in self.machines:
            prob = machine.calculate_failure_probability()
            expected_loss = prob * (self.costs['failure_base_cost'] + 
                                   self.costs['failure_time_cost'] * 10)  # Assume 10 time units
            failure_risk += expected_loss
        
        # Maintenance benefit (negative cost)
        # This is implicitly captured by reduced degradation
        
        reward = -deg_cost - failure_risk
        
        return reward
    
    def _get_state(self) -> np.ndarray:
        """
        Get current state vector
        
        State includes:
        1. Batch features (top K jobs by priority)
        2. Machine features (all machines)
        3. Buffer features (all buffers)
        4. System features (global info)
        """
        state_components = []
        
        # 1. Batch features (top 5 jobs)
        schedulable_jobs = self._get_schedulable_jobs()
        # Sort by priority and slack time
        schedulable_jobs.sort(key=lambda j: (-j.priority, j.calculate_slack_time(self.current_time)))
        
        max_jobs = 5
        for i in range(max_jobs):
            if i < len(schedulable_jobs):
                job = schedulable_jobs[i]
                features = job.get_state_features(self.current_time)
                state_components.extend([
                    features['priority'],
                    features['num_remaining_ops'] / self.num_stages,
                    features['slack_time_normalized'],
                    features['wait_time'] / 100.0,  # Normalize
                    float(features['is_urgent']),
                    features['completion_ratio'],
                    features['current_stage'] / self.num_stages,
                    1.0  # Job exists
                ])
            else:
                state_components.extend([0.0] * 8)  # Padding
        
        # 2. Machine features
        for machine in self.machines:
            features = machine.get_state_features()
            features['time_since_maintenance'] = self.current_time - machine.last_maintenance_time
            state_components.extend([
                features['degradation_state'],
                features['is_available'],
                features['has_job'],
                features['remaining_time'] / 20.0,  # Normalize
                features['utilization'],
                features['failure_probability'],
                features['time_since_maintenance'] / 100.0,  # Normalize
                features['stage'] / self.num_stages,
                float(machine.num_maintenances > 0)
            ])
        
        # 3. Buffer features
        for buffer in self.buffers:
            features = buffer.get_state_features(self.current_time)
            state_components.extend([
                features['occupancy_rate'],
                features['is_full'],
                features['is_empty'],
                features['avg_waiting_time'] / 50.0,  # Normalize
                features['num_urgent_jobs'] / 10.0,  # Normalize
                features['occupancy'] / self.buffer_capacity,
                features['stage'] / self.num_stages,
                0.0  # Reserved
            ])
        
        # 4. System features
        num_delayed = sum(1 for j in self.active_jobs if j.calculate_slack_time(self.current_time) < 0)
        avg_machine_deg = np.mean([m.degradation_state for m in self.machines])
        total_load = sum(len(b.jobs) for b in self.buffers)
        
        state_components.extend([
            self.current_time / self.simulation_time,  # Normalized time
            total_load / (self.buffer_capacity * self.num_stages),  # Normalized load
            num_delayed / max(1, len(self.active_jobs)),  # Ratio of delayed jobs
            avg_machine_deg,
            len(self.completed_jobs) / max(1, self.next_job_id),  # Completion rate
            len(self.active_jobs) / 20.0  # Normalized active jobs
        ])
        
        state = np.array(state_components, dtype=np.float32)
        
        # Clip to reasonable range
        state = np.clip(state, -10.0, 10.0)
        
        return state
    
    def get_valid_actions(self) -> np.ndarray:
        """
        Get mask of valid actions (1=valid, 0=invalid)
        
        Returns:
            Binary mask of shape (max_actions,)
        """
        valid_mask = np.zeros(self.max_actions, dtype=np.float32)
        
        schedulable_jobs = self._get_schedulable_jobs()
        maintainable_machines = self._get_maintainable_machines()
        
        # Scheduling actions
        for job_idx, job in enumerate(schedulable_jobs):
            eligible_machines = job.get_eligible_machines()
            for machine_id in eligible_machines:
                machine = self.machines[machine_id]
                if machine.is_available and machine.current_job is None:
                    action_idx = job_idx * self.num_machines + machine_id
                    if action_idx < self.max_actions:
                        valid_mask[action_idx] = 1.0
        
        # Maintenance actions
        offset = len(schedulable_jobs) * self.num_machines
        for idx, machine_id in enumerate(maintainable_machines):
            action_idx = offset + idx
            if action_idx < self.max_actions:
                valid_mask[action_idx] = 1.0
        
        # If no valid actions, allow idle
        if valid_mask.sum() == 0:
            valid_mask[0] = 1.0
        
        return valid_mask
    
    def get_metrics(self) -> Dict:
        """Get performance metrics"""
        total_time = max(1.0, self.current_time)
        
        # Calculate total profit
        total_profit = (self.total_revenue - 
                       self.total_production_cost - 
                       self.total_maintenance_cost - 
                       self.total_delay_penalty - 
                       self.total_degradation_cost -
                       self.total_failure_cost)
        
        # Machine utilization
        avg_utilization = np.mean([m.get_utilization() for m in self.machines])
        
        # Average degradation
        avg_degradation = np.mean([m.degradation_state for m in self.machines])
        
        # Failure rate
        total_failures = sum(m.num_failures for m in self.machines)
        failure_rate = total_failures / (len(self.machines) * total_time) * 1000  # Per 1000 time units
        
        # On-time delivery rate
        if self.completed_jobs:
            on_time = sum(1 for j in self.completed_jobs if not j.is_delayed)
            on_time_rate = on_time / len(self.completed_jobs)
        else:
            on_time_rate = 0.0
        
        # Average completion time
        if self.completed_jobs:
            avg_completion_time = np.mean([j.completion_time - j.arrival_time 
                                          for j in self.completed_jobs])
        else:
            avg_completion_time = 0.0
        
        return {
            'total_profit': total_profit,
            'total_revenue': self.total_revenue,
            'total_production_cost': self.total_production_cost,
            'total_maintenance_cost': self.total_maintenance_cost,
            'total_delay_penalty': self.total_delay_penalty,
            'total_degradation_cost': self.total_degradation_cost,
            'total_failure_cost': self.total_failure_cost,
            'num_completed_jobs': len(self.completed_jobs),
            'num_active_jobs': len(self.active_jobs),
            'avg_machine_utilization': avg_utilization,
            'avg_machine_degradation': avg_degradation,
            'total_failures': total_failures,
            'failure_rate': failure_rate,
            'on_time_delivery_rate': on_time_rate,
            'avg_completion_time': avg_completion_time,
            'num_pm': sum(m.num_pm for m in self.machines),
            'num_om': sum(m.num_om for m in self.machines),
            'om_ratio': sum(m.num_om for m in self.machines) / max(1, sum(m.num_maintenances for m in self.machines))
        }
