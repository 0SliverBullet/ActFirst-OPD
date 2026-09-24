# -*- coding: utf-8 -*-
"""Workflow module"""
from trinity.common.workflows.workflow import Task, Workflow
from trinity.utils.registry import Registry

WORKFLOWS: Registry = Registry(
    "workflows",
    default_mapping={
        "OPD_alfworld_workflow": "trinity.common.workflows.envs.TCOD.alfworld.OPD_workflow.OnPolicyDistillVerlAgentAlfworldWorkflow",
        "action_first_opd_alfworld_workflow": "trinity.common.workflows.envs.TCOD.alfworld.action_first_OPD_workflow.ActionFirstOpdAlfworldWorkflow",
        "action_completion_opd_alfworld_workflow": "trinity.common.workflows.envs.TCOD.alfworld.action_completion_OPD_workflow.ActionCompletionOpdAlfworldWorkflow",
        "turnopd_alfworld_workflow": "trinity.common.workflows.envs.TCOD.alfworld.TurnOPD_workflow.TurnOPDAlfworldWorkflow",
        "TCOD_f2b_alfworld_workflow": "trinity.common.workflows.envs.TCOD.alfworld.TCOD_f2b_workflow.TCOD_f2b_alfworld_workflow",
        "OPD_scienceworld_workflow": "trinity.common.workflows.envs.TCOD.scienceworld.OPD_workflow.OnPolicyDistillVerlAgentScienceworldWorkflow",
        "action_first_opd_scienceworld_workflow": "trinity.common.workflows.envs.TCOD.scienceworld.action_first_OPD_workflow.ActionFirstOpdScienceworldWorkflow",
        "action_completion_opd_scienceworld_workflow": "trinity.common.workflows.envs.TCOD.scienceworld.action_completion_OPD_workflow.ActionCompletionOpdScienceworldWorkflow",
        "TCOD_f2b_scienceworld_workflow": "trinity.common.workflows.envs.TCOD.scienceworld.TCOD_f2b_workflow.TCOD_f2b_scienceworld_workflow",
        "turnopd_scienceworld_workflow": "trinity.common.workflows.envs.TCOD.scienceworld.TurnOPD_workflow.TurnOPDScienceworldWorkflow",
        "OPD_webshop_workflow": "trinity.common.workflows.envs.TCOD.webshop.OPD_workflow.OnPolicyDistillVerlAgentWebshopWorkflow",
        "action_first_opd_webshop_workflow": "trinity.common.workflows.envs.TCOD.webshop.action_first_OPD_workflow.ActionFirstOpdWebshopWorkflow",
        "action_completion_opd_webshop_workflow": "trinity.common.workflows.envs.TCOD.webshop.action_completion_OPD_workflow.ActionCompletionOpdWebshopWorkflow",
        "TCOD_f2b_webshop_workflow": "trinity.common.workflows.envs.TCOD.webshop.TCOD_f2b_workflow.TCOD_f2b_webshop_workflow",
        "turnopd_webshop_workflow": "trinity.common.workflows.envs.TCOD.webshop.TurnOPD_workflow.TurnOPDWebshopWorkflow",
    },
)

__all__ = [
    "Task",
    "Workflow",
    "WORKFLOWS",
]
