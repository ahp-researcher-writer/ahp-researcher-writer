import asyncio, json, os

from a2a.helpers import (
    get_message_text,
    new_task_from_user_message,
    new_text_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Role, TaskState
from research_history import get_research_history, save_research


class ClarificationNeeded(Exception):
    """The agent needs more detail from the user before it can research.

    Lives here (not in research_service) so the executor can catch it without
    importing the heavy research code, which keeps A2A_DRY_RUN=1 lightweight.
    """


def build_brief(context: RequestContext) -> str:
    """Combine earlier user messages on this task with the current one.

    When the task was paused for clarification, the user's reply arrives as a new
    message on the same task. Joining it with the original request means nobody
    has to retype the question.
    """
    task = context.current_task
    cur = context.message
    # Earlier user messages, skipping the current one by id (not by text: "yes" can repeat).
    msgs = [m for m in (task.history if task and task.history else [])
            if m.role == Role.ROLE_USER and m.message_id != cur.message_id]
    msgs.append(cur)
    texts = [t for t in (get_message_text(m) for m in msgs) if t]
    if len(texts) <= 1:
        return texts[0] if texts else ""

    # A reply like "yes" means nothing alone: include the question it answers.
    question = ""
    if (task and task.status and task.status.message
            and task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED):
        question = get_message_text(task.status.message)
    answers = " / ".join(texts[1:])
    if question:
        return (f'{texts[0]}\n\n(Clarification: you asked "{question}" and the user '
                f'answered "{answers}". Do not ask this again.)')
    return (f'{texts[0]}\n\n(Clarification answered by the user: "{answers}". '
            f'Do not ask this again.)')


class ResearcherExecutor(AgentExecutor):

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if not task:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue=event_queue,
                              task_id=task.id, context_id=task.context_id)

        await updater.update_status(
            state=TaskState.TASK_STATE_WORKING,
            message=new_text_message("Researching..."),
        )

        brief = build_brief(context)
        print("BRIEF:", repr(brief), flush=True)
        loop = asyncio.get_running_loop()

        def on_status(msg: str) -> None:
            """Called from the worker thread: shows 'Researching...' / 'Writing the draft...'."""
            asyncio.run_coroutine_threadsafe(
                updater.update_status(state=TaskState.TASK_STATE_WORKING,
                                      message=new_text_message(msg)),
                loop,
            )

        try:
            history = await asyncio.to_thread(get_research_history, task.context_id)
            history = [entry for entry in history if entry["task_id"] != task.id]
            print(f"[HISTORY] Context: {task.context_id}")
            print(f"[HISTORY] Found {len(history)} previous rounds.")
            if os.getenv("A2A_DRY_RUN") == "1":
                data = {"objective": brief, "findings": [], "open_questions": ["dry run"]}
                report = ""
            elif os.getenv("PIPELINE_MODE") == "writer":
                from pipeline_service import run_pipeline
                result = await asyncio.to_thread(run_pipeline, brief, on_status, history)
                data, report = result["research"], result["report"]
                data = {**data, "extra_research": result["extra_research"],
                        "rounds": result["rounds"]}
            else:
                from research_service import run_research
                data = await asyncio.to_thread(run_research, brief,history)
                report = ""

            if report:
                await updater.add_artifact(
                    parts=[new_text_part(text=report, media_type="text/markdown")],
                    name="report.md",
                )
            await updater.add_artifact(
                parts=[new_text_part(text=json.dumps(data, ensure_ascii=False),
                                     media_type="application/json")],
                name="research_output",
            )
            await asyncio.to_thread(save_research, task.context_id, task.id, brief, data)
            print(f"[HISTORY] Saved research for task {task.id}")
            await updater.update_status(
                state=TaskState.TASK_STATE_COMPLETED,
                message=new_text_message("Done"),
            )
        except ClarificationNeeded as e:
            # Pause instead of failing: the caller answers on the same task id.
            await updater.update_status(
                state=TaskState.TASK_STATE_INPUT_REQUIRED,
                message=new_text_message(str(e)),
            )
        except Exception as e:
            await updater.update_status(
                state=TaskState.TASK_STATE_FAILED,
                message=new_text_message(f"Research failed: {e}"),
            )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("Cancel is not supported yet")
