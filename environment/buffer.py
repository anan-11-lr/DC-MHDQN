"""
Buffer class for FJSP environment
Manages work-in-progress (WIP) between stages
"""

from typing import List, Optional
from .job import Job


class Buffer:
    """
    Represents a buffer between production stages
    Stores jobs waiting for processing at the next stage
    
    Attributes:
        buffer_id (int): Unique identifier
        stage (int): Which stage this buffer feeds into
        capacity (int): Maximum number of jobs that can be stored
        jobs (List[Job]): Jobs currently in buffer
        is_blocked (bool): Whether buffer is full (blocking upstream)
    """
    
    def __init__(self, buffer_id: int, stage: int, capacity: int = 10):
        """
        Initialize a buffer
        
        Args:
            buffer_id: Unique identifier
            stage: Stage number this buffer feeds into
            capacity: Maximum capacity
        """
        self.buffer_id = buffer_id
        self.stage = stage
        self.capacity = capacity
        self.jobs: List[Job] = []
    
    @property
    def is_full(self) -> bool:
        """Check if buffer is at capacity"""
        return len(self.jobs) >= self.capacity
    
    @property
    def is_empty(self) -> bool:
        """Check if buffer is empty"""
        return len(self.jobs) == 0
    
    @property
    def occupancy(self) -> int:
        """Current number of jobs in buffer"""
        return len(self.jobs)
    
    @property
    def occupancy_rate(self) -> float:
        """Occupancy rate [0, 1]"""
        return self.occupancy / self.capacity if self.capacity > 0 else 0.0
    
    def can_add(self) -> bool:
        """Check if buffer can accept another job"""
        return not self.is_full
    
    def add_job(self, job: Job) -> bool:
        """
        Add a job to the buffer
        
        Args:
            job: Job to add
            
        Returns:
            True if successful, False if buffer is full
        """
        if self.is_full:
            return False
        
        self.jobs.append(job)
        return True
    
    def remove_job(self, job: Job) -> bool:
        """
        Remove a specific job from buffer
        
        Args:
            job: Job to remove
            
        Returns:
            True if successful, False if job not found
        """
        if job in self.jobs:
            self.jobs.remove(job)
            return True
        return False
    
    def get_jobs_for_stage(self, stage: int) -> List[Job]:
        """
        Get all jobs whose current operation is for the specified stage
        
        Args:
            stage: Stage number
            
        Returns:
            List of jobs ready for that stage
        """
        return [job for job in self.jobs if job.current_stage == stage]
    
    def peek_next(self) -> Optional[Job]:
        """Get the next job to be processed (FIFO) without removing it"""
        if self.is_empty:
            return None
        return self.jobs[0]
    
    def get_waiting_time(self, job: Job, current_time: float) -> float:
        """
        Calculate how long a job has been waiting in this buffer
        
        Args:
            job: Job to check
            current_time: Current simulation time
            
        Returns:
            Waiting time
        """
        if job not in self.jobs:
            return 0.0
        
        # Calculate time since last operation completed
        if job.current_op_idx > 0:
            last_op = job.operations[job.current_op_idx - 1]
            if last_op.end_time is not None:
                return current_time - last_op.end_time
        
        # If no previous operation, waiting since arrival
        return current_time - job.arrival_time
    
    def get_state_features(self, current_time: float) -> dict:
        """
        Get buffer state features for RL agent
        
        Args:
            current_time: Current simulation time
            
        Returns:
            Dictionary of state features
        """
        # Calculate average waiting time
        avg_wait = 0.0
        if self.jobs:
            total_wait = sum(self.get_waiting_time(job, current_time) for job in self.jobs)
            avg_wait = total_wait / len(self.jobs)
        
        # Count urgent jobs (slack time < 0)
        num_urgent = sum(1 for job in self.jobs if job.calculate_slack_time(current_time) < 0)
        
        return {
            'buffer_id': self.buffer_id,
            'stage': self.stage,
            'occupancy': self.occupancy,
            'occupancy_rate': self.occupancy_rate,
            'is_full': float(self.is_full),
            'is_empty': float(self.is_empty),
            'avg_waiting_time': avg_wait,
            'num_urgent_jobs': num_urgent,
        }
    
    def reset(self):
        """Reset buffer to empty state"""
        self.jobs.clear()
    
    def __repr__(self) -> str:
        return f"Buffer(id={self.buffer_id}, stage={self.stage}, occupancy={self.occupancy}/{self.capacity})"
    
    def __len__(self) -> int:
        return self.occupancy
