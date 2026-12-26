"""
AGI Memory Phase 4 MCP Tools

Exposes Phase 4 capabilities via Model Context Protocol:
- Meta-cognitive awareness
- Knowledge gap tracking
- Self-improvement cycles
- Reasoning strategy management
- Performance tracking
- Multi-agent coordination
"""

import logging
from typing import Dict, List, Any, Optional
from pathlib import Path

from agi.metacognition import MetaCognition, PerformanceTracker
from agi.self_improvement import SelfImprovement, CoordinationManager

logger = logging.getLogger("agi_tools_phase4")


def register_agi_phase4_tools(app, db_path: Path):
    """Register Phase 4 AGI tools with FastMCP server"""

    # Initialize managers
    metacog = MetaCognition()
    performance = PerformanceTracker()
    improvement = SelfImprovement()
    coordination = CoordinationManager()

    # ========================================================================
    # META-COGNITIVE AWARENESS TOOLS
    # ========================================================================

    @app.tool()
    def record_metacognitive_state(
        agent_id: str,
        session_id: Optional[str] = None,
        self_awareness: float = 0.5,
        knowledge_awareness: float = 0.5,
        process_awareness: float = 0.5,
        limitation_awareness: float = 0.5,
        cognitive_load: float = 0.5,
        confidence_level: float = 0.5,
        task_context: Optional[Dict[str, Any]] = None,
        reasoning_trace: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Store one row of agent-reported awareness numbers.

        Every value (self/knowledge/process/limitation awareness, cognitive load,
        confidence) is supplied by the caller and written to the metacognition table in
        memory.db as given. Nothing is measured, inferred or validated here, and no
        other tool or recall path reads these values to change behavior.

        Returns:
            state_id and recorded values
        """
        state_id = metacog.record_metacognitive_state(
            agent_id=agent_id,
            session_id=session_id,
            self_awareness=self_awareness,
            knowledge_awareness=knowledge_awareness,
            process_awareness=process_awareness,
            limitation_awareness=limitation_awareness,
            cognitive_load=cognitive_load,
            confidence_level=confidence_level,
            task_context=task_context,
            reasoning_trace=reasoning_trace
        )

        return {
            "state_id": state_id,
            "agent_id": agent_id,
            "self_awareness": self_awareness,
            "knowledge_awareness": knowledge_awareness,
            "process_awareness": process_awareness,
            "limitation_awareness": limitation_awareness,
            "cognitive_load": cognitive_load,
            "confidence_level": confidence_level
        }

    @app.tool()
    def get_current_metacognitive_state(
        agent_id: str
    ) -> Optional[Dict[str, Any]]:
        """
        Read back the latest row written by record_metacognitive_state for this agent.

        Returns exactly the caller-supplied numbers stored earlier, or None if none
        were recorded. It is a lookup, not an assessment of the agent.

        """
        return metacog.get_current_state(agent_id)

    # ========================================================================
    # KNOWLEDGE GAP TOOLS
    # ========================================================================

    @app.tool()
    def identify_knowledge_gap(
        agent_id: str,
        domain: str,
        gap_description: str,
        gap_type: str = "factual",
        severity: float = 0.5,
        discovered_by: str = "self-reflection",
        discovery_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Store a caller-described knowledge gap as a row (domain, text, type, severity).

        Nothing detects gaps: the description, type and severity are caller input
        written to memory.db unchanged. No learning is scheduled and no other
        component reads the gap list.

        Returns:
            gap_id and details
        """
        gap_id = metacog.identify_knowledge_gap(
            agent_id=agent_id,
            domain=domain,
            gap_description=gap_description,
            gap_type=gap_type,
            severity=severity,
            discovered_by=discovered_by,
            discovery_context=discovery_context
        )

        return {
            "gap_id": gap_id,
            "domain": domain,
            "gap_type": gap_type,
            "severity": severity,
            "status": "open"
        }

    @app.tool()
    def get_knowledge_gaps(
        agent_id: str,
        status: Optional[str] = None,
        min_severity: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        List stored knowledge-gap rows, as written by identify_knowledge_gap.

        A filtered SQLite read; it does not detect or rank new gaps.

        """
        return metacog.get_knowledge_gaps(
            agent_id=agent_id,
            status=status,
            min_severity=min_severity
        )

    @app.tool()
    def update_gap_learning_progress(
        gap_id: int,
        learning_progress: float,
        learning_plan: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Overwrite the caller-reported progress value on a stored knowledge-gap row.

        Records what the caller reports; no learning is performed or verified. A
        progress value of 1.0 or more marks the gap resolved, and an optional
        learning plan is stored as given.

        Returns:
            Updated gap status
        """
        metacog.update_gap_progress(
            gap_id=gap_id,
            learning_progress=learning_progress,
            learning_plan=learning_plan
        )

        return {
            "gap_id": gap_id,
            "learning_progress": learning_progress,
            "status": "resolved" if learning_progress >= 1.0 else "learning"
        }

    # ========================================================================
    # REASONING STRATEGY TOOLS
    # ========================================================================

    @app.tool()
    def track_reasoning_strategy(
        agent_id: str,
        strategy_name: str,
        strategy_type: str,
        success: bool,
        confidence: float,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Record one caller-reported use of a named reasoning strategy (success flag, confidence).

        The tool counts usage and updates success statistics from the flags callers
        send; it does not observe the reasoning itself, and strategy_type is a free
        label. Returns an echo of the inputs, not the updated statistics.

        Returns:
            Updated strategy statistics
        """
        metacog.track_reasoning_strategy(
            agent_id=agent_id,
            strategy_name=strategy_name,
            strategy_type=strategy_type,
            success=success,
            confidence=confidence,
            context=context
        )

        return {
            "strategy_name": strategy_name,
            "strategy_type": strategy_type,
            "success": success,
            "confidence": confidence
        }

    @app.tool()
    def get_effective_reasoning_strategies(
        agent_id: str,
        min_success_rate: float = 0.6,
        min_usage: int = 3
    ) -> List[Dict[str, Any]]:
        """
        List strategies whose caller-reported success rate and usage count pass the given minimums.

        A SQLite aggregate over data callers supplied via track_reasoning_strategy;
        the result is only as meaningful as those self-reports, and nothing applies
        the strategies.

        Returns:
            List of effective strategies with statistics
        """
        return metacog.get_effective_strategies(
            agent_id=agent_id,
            min_success_rate=min_success_rate,
            min_usage=min_usage
        )

    # ========================================================================
    # PERFORMANCE TRACKING TOOLS
    # ========================================================================

    @app.tool()
    def update_performance_metric(
        agent_id: str,
        metric_name: str,
        metric_category: str,
        current_value: float,
        target_value: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Append a caller-supplied value to a named metric's history (last 100 kept).

        The first call for a metric also sets its baseline to that value. The value is
        not measured by this server. The return value only echoes the inputs; trend
        labels are not computed here and appear only if get_performance_trends reads
        them from the performance_trends view.

        Returns:
            Updated metric with trend
        """
        performance.update_metric(
            agent_id=agent_id,
            metric_name=metric_name,
            metric_category=metric_category,
            current_value=current_value,
            target_value=target_value
        )

        return {
            "metric_name": metric_name,
            "metric_category": metric_category,
            "current_value": current_value,
            "target_value": target_value
        }

    @app.tool()
    def get_performance_trends(
        agent_id: str,
        category: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Read rows of the performance_trends view for the agent.

        Reports what update_performance_metric callers stored; trend values come from
        the view definition in memory.db, not from this tool.

        Returns:
            List of metrics with trends and progress
        """
        return performance.get_performance_trends(
            agent_id=agent_id,
            category=category
        )

    # ========================================================================
    # SELF-IMPROVEMENT CYCLE TOOLS
    # ========================================================================

    @app.tool()
    def start_improvement_cycle(
        agent_id: str,
        cycle_type: str,
        improvement_goals: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Create a cycle row holding the caller's improvement goals.

        Bookkeeping only: it starts no improvement process and measures nothing.
        Returns the new cycle_id. The cycle_type label is free text to the store.

        Returns:
            cycle_id and cycle_number
        """
        cycle_id = improvement.start_improvement_cycle(
            agent_id=agent_id,
            cycle_type=cycle_type,
            improvement_goals=improvement_goals
        )

        return {
            "cycle_id": cycle_id,
            "agent_id": agent_id,
            "cycle_type": cycle_type,
            "status": "started"
        }

    @app.tool()
    def assess_baseline_performance(
        cycle_id: int,
        baseline_metrics: Dict[str, float],
        identified_weaknesses: List[str]
    ) -> Dict[str, Any]:
        """
        Store caller-supplied baseline metrics and weaknesses on a cycle row.

        Nothing is measured. The returned baseline_performance is the plain mean of the
        values you passed in.

        Returns:
            Baseline assessment summary
        """
        improvement.assess_baseline_performance(
            cycle_id=cycle_id,
            baseline_metrics=baseline_metrics,
            identified_weaknesses=identified_weaknesses
        )

        baseline_performance = sum(baseline_metrics.values()) / len(baseline_metrics)

        return {
            "cycle_id": cycle_id,
            "baseline_performance": baseline_performance,
            "weaknesses_identified": len(identified_weaknesses)
        }

    @app.tool()
    def apply_improvement_strategies(
        cycle_id: int,
        strategies: List[Dict[str, Any]],
        changes: List[str]
    ) -> Dict[str, Any]:
        """
        RECORD the strategies the caller applied and what changed

        This tool applies nothing itself: it stores the caller-supplied
        strategies and change list on the cycle row.

        Returns:
            Application summary
        """
        improvement.apply_improvement_strategies(
            cycle_id=cycle_id,
            strategies=strategies,
            changes=changes
        )

        return {
            "cycle_id": cycle_id,
            "strategies_applied": len(strategies),
            "changes_made": len(changes)
        }

    @app.tool()
    def validate_improvements(
        cycle_id: int,
        new_metrics: Dict[str, float],
        success_criteria: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Compare CALLER-SUPPLIED new metrics against the cycle's stored baseline

        Nothing is measured here: new_metrics come from the caller. The cycle
        is marked successful when they meet success_criteria.

        Returns:
            Validation results with success status
        """
        success = improvement.validate_improvements(
            cycle_id=cycle_id,
            new_metrics=new_metrics,
            success_criteria=success_criteria
        )

        new_performance = sum(new_metrics.values()) / len(new_metrics)

        return {
            "cycle_id": cycle_id,
            "new_performance": new_performance,
            "success": success
        }

    @app.tool()
    def complete_improvement_cycle(
        cycle_id: int,
        lessons_learned: List[str],
        next_recommendations: List[str]
    ) -> Dict[str, Any]:
        """
        Mark a cycle completed and store the caller's lessons and recommendations.

        Text is stored as given; nothing summarizes the cycle or feeds the lessons
        back into any other component.

        Returns:
            Completion summary
        """
        improvement.complete_cycle(
            cycle_id=cycle_id,
            lessons_learned=lessons_learned,
            next_recommendations=next_recommendations
        )

        return {
            "cycle_id": cycle_id,
            "status": "completed",
            "lessons_count": len(lessons_learned),
            "recommendations_count": len(next_recommendations)
        }

    @app.tool()
    def get_improvement_history(
        agent_id: str,
        cycle_type: Optional[str] = None,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        List stored improvement-cycle rows for the agent (optionally by cycle_type).

        A SQLite read of caller-supplied cycle data, newest limit rows.

        Returns:
            List of past improvement cycles
        """
        return improvement.get_improvement_history(
            agent_id=agent_id,
            cycle_type=cycle_type,
            limit=limit
        )

    @app.tool()
    def get_best_improvement_strategies(
        agent_id: str,
        min_success_rate: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Group completed cycles by their stored strategies JSON and return groups at or above min_success_rate.

        Success flags come from validate_improvements, which compares caller-supplied
        metrics, so this ranks self-reported outcomes. It does not test whether a
        strategy caused any improvement.

        Returns:
            List of effective strategies with success rates
        """
        return improvement.get_best_performing_strategies(
            agent_id=agent_id,
            min_success_rate=min_success_rate
        )

    # ========================================================================
    # MULTI-AGENT COORDINATION TOOLS
    # ========================================================================

    @app.tool()
    def send_coordination_message(
        sender_agent_id: str,
        recipient_agent_id: Optional[str],
        message_type: str,
        subject: str,
        message_content: Dict[str, Any],
        priority: float = 0.5,
        requires_response: bool = False
    ) -> Dict[str, Any]:
        """
        Insert a message row into a shared SQLite mailbox (recipient None = broadcast).

        There is no delivery, push or wake-up: a recipient sees the message only when
        it calls receive_coordination_messages. Content is stored as given.

        Returns:
            message_id
        """
        message_id = coordination.send_message(
            sender_agent_id=sender_agent_id,
            recipient_agent_id=recipient_agent_id,
            message_type=message_type,
            subject=subject,
            message_content=message_content,
            priority=priority,
            requires_response=requires_response
        )

        return {
            "message_id": message_id,
            "sender": sender_agent_id,
            "recipient": recipient_agent_id or "ALL",
            "priority": priority
        }

    @app.tool()
    def receive_coordination_messages(
        agent_id: str,
        status: str = "pending"
    ) -> List[Dict[str, Any]]:
        """
        Read this agent's mailbox rows with the given status and mark them delivered.

        Polling only; the read changes message status as a side effect.

        Returns:
            List of messages for this agent
        """
        return coordination.receive_messages(
            agent_id=agent_id,
            status=status
        )

    @app.tool()
    def acknowledge_coordination_message(
        message_id: int,
        response_content: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Set a mailbox row to acknowledged and, if response_content is given, insert a reply row.

        Only the mailbox rows change; no task is executed or tracked beyond the status.

        Returns:
            Acknowledgment status
        """
        coordination.acknowledge_message(
            message_id=message_id,
            response_content=response_content
        )

        return {
            "message_id": message_id,
            "status": "acknowledged",
            "response_sent": response_content is not None
        }

    @app.tool()
    def get_pending_coordination_tasks(
        agent_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        List pending mailbox rows (optionally for one agent), ordered by priority and age.

        A SQLite read of messages callers sent; it does not create or assign tasks.

        Returns:
            List of pending coordination messages
        """
        return coordination.get_pending_coordination(agent_id=agent_id)

    logger.info("✅ AGI Phase 4 tools registered: Meta-Cognition & Self-Improvement")
