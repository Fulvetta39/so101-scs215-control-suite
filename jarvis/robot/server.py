from __future__ import annotations

from typing import Literal

import asyncio
import logging
import math
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from .camera import CameraError, CameraService
from .config import Settings, load_settings
from .qwen_agent import AgentError, QwenRobotAgent
from .robot import ArmController, RobotError
from .skills import SkillStore, SkillTeacher, clean_name
from .gaze import Gaze
from .face_follow import STAY_AFTER_MOTION_S, FaceFollower, face_visible, search_for_face
from .find import ObjectFinder
from .see_act import SeeActLoop, directions_to_joints
from .tictactoe import TicTacToe
from .watcher import WatchRunner, find_perception_python
from .commands import MOTION_JOINTS, Command, CommandRunner, looks_garbled, parse, short_error
from .voice import Intent, VoiceError, VoiceService

LOGGER = logging.getLogger(__name__)


@dataclass
class Runtime:
    settings: Settings
    camera: CameraService
    arm: ArmController
    agent: QwenRobotAgent | None = None
    teacher: SkillTeacher | None = None
    watcher: WatchRunner | None = None
    commands: CommandRunner | None = None
    voice: VoiceService | None = None
    see_act: SeeActLoop | None = None
    finder: ObjectFinder | None = None
    face_follow: FaceFollower | None = None
    game: TicTacToe | None = None
    startup_errors: list[str] = field(default_factory=list)
    agent_error: str | None = None
    servo_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_servo_command_s: float = 0.0
    last_smooth_command_s: float = 0.0


class SkillName(BaseModel):
    name: str = Field(min_length=1, max_length=32)


class WatchedSample(BaseModel):
    t: float
    dx: float = Field(ge=-1.0, le=1.0)
    dy: float = Field(ge=-1.0, le=1.0)
    droll: float = Field(ge=-180.0, le=180.0)


class WatchedMotion(BaseModel):
    name: str = Field(min_length=1, max_length=32)
    hand_ratio: float = Field(ge=0.0, le=1.0)
    draft: bool = False
    samples: list[WatchedSample] = Field(min_length=1, max_length=600)


class WatchedArmSample(BaseModel):
    t: float
    dshoulder: float = Field(ge=-180.0, le=180.0)
    delbow: float = Field(ge=-180.0, le=180.0)
    dwrist: float = Field(ge=-180.0, le=180.0)


class WatchedArmMotion(BaseModel):
    name: str = Field(min_length=1, max_length=32)
    visible_ratio: float = Field(ge=0.0, le=1.0)
    side: Literal["right", "left"] = "right"
    mirror: bool = True
    draft: bool = False
    samples: list[WatchedArmSample] = Field(min_length=1, max_length=600)


class WatchedGripSample(BaseModel):
    t: float
    open: float = Field(ge=0.0, le=1.0)


class WatchedGripMotion(BaseModel):
    samples: list[WatchedGripSample] = Field(min_length=1, max_length=600)


class WatchRequest(BaseModel):
    name: str = Field(default="新动作", min_length=1, max_length=32)
    mode: Literal["auto", "hand", "arm"] = "auto"


class SkillPlay(BaseModel):
    speed: float = Field(default=0.5, ge=0.1, le=1.0)


class ServoCorrection(BaseModel):
    deltas: dict[str, float] = Field(min_length=1, max_length=3)


def build_runtime(settings: Settings) -> Runtime:
    # The handoff keeps one .env next to the project folder; a local one wins.
    load_dotenv(settings.root / ".env")
    load_dotenv(settings.root.parent / ".env")
    camera = CameraService(settings.camera)
    arm = ArmController(settings.robot)
    runtime = Runtime(settings=settings, camera=camera, arm=arm)
    runtime.teacher = SkillTeacher(arm, SkillStore(settings.robot.skills_file))
    runtime.watcher = WatchRunner(settings.root)
    runtime.commands = CommandRunner(arm, runtime.teacher, runtime.watcher)

    try:
        camera.start()
    except Exception as exc:
        runtime.startup_errors.append(f"相机启动失败：{exc}")
        LOGGER.exception("Camera startup failed")

    try:
        arm.connect()
    except Exception as exc:
        runtime.startup_errors.append(f"机械臂连接失败：{exc}")
        LOGGER.exception("Robot startup failed")

    # After connecting: the saved corners only make sense with the arm's own
    # units per degree, which come from its calibration.
    runtime.game = TicTacToe(
        arm, runtime.teacher, camera.jpeg, settings.robot.skills_file.parent / "tictactoe.json"
    )

    if settings.robot.face_follow and settings.robot.backend != "mock":
        runtime.face_follow = FaceFollower(settings.root, lambda: _busy(runtime))
        # Start still; "看着我" turns following on.
        runtime.face_follow.wanted = os.getenv("JARVIS_FOLLOW_PAUSED") != "1"

    if settings.llm.enabled:
        try:
            runtime.voice = VoiceService(settings.llm)
            runtime.see_act = make_see_act(runtime, settings.llm)
            runtime.finder = make_finder(runtime, settings.llm)
        except VoiceError as exc:
            runtime.agent_error = str(exc)
        try:
            runtime.agent = QwenRobotAgent(
                settings.llm,
                arm,
                camera,
                max_turn_motion_degrees=settings.robot.max_turn_motion_degrees,
                teacher=runtime.teacher,
                watcher=runtime.watcher,
            )
        except Exception as exc:
            runtime.agent_error = str(exc)
            runtime.startup_errors.append(str(exc))
            LOGGER.warning("Agent model client is not ready: %s", exc)
    return runtime


def runtime_from_request(request: Request) -> Runtime:
    return request.app.state.runtime


def _busy(runtime: Runtime) -> bool:
    """小贾 is doing something, so face following must keep its hands off."""
    status = runtime.arm.status()
    return bool(
        status.get("stopped")
        or status.get("torque_off")
        or (runtime.commands is not None and runtime.commands.moving)
        or (runtime.teacher is not None and runtime.teacher.teaching)
        or runtime.arm.guiding
        or (runtime.watcher is not None and runtime.watcher.running)
        or (runtime.see_act is not None and runtime.see_act.running)
    )


def _quiet_follow(runtime: Runtime, seconds: float = STAY_AFTER_MOTION_S) -> None:
    """Pause face following before 小贾 does something else with the arm."""
    if runtime.face_follow is None:
        return
    runtime.face_follow.hold(seconds)
    if runtime.arm.status().get("smooth_tracking"):
        runtime.arm.stop_smooth_tracking()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    runtime = await asyncio.to_thread(build_runtime, settings)
    app.state.runtime = runtime
    follow_timer = None
    if runtime.face_follow is not None and runtime.arm.status()["connected"]:
        # Give the server a moment to accept /api/frame before the tracker asks.
        def start_follow() -> None:
            error = runtime.face_follow.start()
            if error:
                runtime.startup_errors.append(error)

        follow_timer = threading.Timer(3.0, start_follow)
        follow_timer.daemon = True
        follow_timer.start()
    yield
    if follow_timer is not None:
        follow_timer.cancel()
    if runtime.face_follow is not None:
        await asyncio.to_thread(runtime.face_follow.stop)
    runtime.watcher.stop()
    await asyncio.to_thread(runtime.camera.stop)
    if runtime.arm.status()["connected"]:
        await asyncio.to_thread(runtime.arm.disconnect)


app = FastAPI(
    title="SO101 Omni Agent",
    description="Voice-and-vision control for an SO101 robot arm.",
    lifespan=lifespan,
)

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


@app.get("/", include_in_schema=False)
async def index() -> RedirectResponse:
    return RedirectResponse(url="/demo")


@app.get("/agent", include_in_schema=False)
async def legacy_agent() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/demo", include_in_schema=False)
async def unified_demo() -> FileResponse:
    return FileResponse(WEB_DIR / "demo.html")


@app.get("/api/status")
async def status(request: Request) -> dict:
    runtime = runtime_from_request(request)
    llm = runtime.settings.llm
    return {
        "ok": not runtime.startup_errors,
        "agent_ready": runtime.agent is not None,
        "agent_error": runtime.agent_error,
        "startup_errors": runtime.startup_errors,
        "features": {
            "voice_agent": runtime.settings.llm.enabled,
            "visual_tracking": True,
        },
        "model": llm.model,
        "base_url": llm.base_url,
        "camera": runtime.camera.status(),
        "robot": runtime.arm.status(),
    }


@app.get("/api/frame")
async def frame(request: Request) -> Response:
    runtime = runtime_from_request(request)
    try:
        jpeg = await asyncio.to_thread(runtime.camera.jpeg)
    except CameraError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/api/stream")
async def stream(request: Request) -> StreamingResponse:
    runtime = runtime_from_request(request)

    async def frames():
        boundary = b"--frame\r\n"
        while not await request.is_disconnected():
            try:
                jpeg = await asyncio.to_thread(runtime.camera.jpeg)
            except CameraError:
                await asyncio.sleep(0.5)
                continue
            yield (
                boundary
                + b"Content-Type: image/jpeg\r\nContent-Length: "
                + str(len(jpeg)).encode("ascii")
                + b"\r\n\r\n"
                + jpeg
                + b"\r\n"
            )
            await asyncio.sleep(1.0 / max(1, runtime.settings.camera.fps))

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.post("/api/chat")
async def chat(
    request: Request,
    text: str = Form(default=""),
    audio: UploadFile | None = File(default=None),
) -> dict:
    runtime = runtime_from_request(request)
    if runtime.agent is None:
        raise HTTPException(
            status_code=503,
            detail=runtime.agent_error or "多模态 Agent 尚未就绪。",
        )
    if not text.strip() and audio is None:
        raise HTTPException(status_code=400, detail="请提供语音或文字指令。")

    wav: bytes | None = None
    if audio is not None:
        if audio.content_type and not (
            audio.content_type.startswith("audio/")
            or audio.content_type == "application/octet-stream"
        ):
            raise HTTPException(status_code=415, detail="上传内容不是音频文件。")
        wav = await audio.read()
        if len(wav) < 44:
            raise HTTPException(status_code=400, detail="录音为空，请重新录制。")
        if len(wav) > 9_500_000:
            raise HTTPException(status_code=413, detail="录音过长，请控制在约 60 秒以内。")

    try:
        result = await asyncio.to_thread(runtime.agent.chat, text, wav)
    except AgentError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except RobotError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "reply": result.text,
        "actions": result.actions,
        "rounds": result.rounds,
    }


@app.post("/api/voice")
async def voice(
    request: Request,
    text: str = Form(default=""),
    audio: UploadFile | None = File(default=None),
) -> dict:
    """One chat turn: speech/text -> fixed command, or a short chat reply."""
    runtime = runtime_from_request(request)
    said = text.strip()
    if not said and audio is not None:
        if runtime.voice is None:
            raise HTTPException(status_code=503, detail=runtime.agent_error or "语音服务未就绪。")
        wav = await audio.read()
        if len(wav) < 44 or len(wav) > 9_500_000:
            raise HTTPException(status_code=400, detail="录音为空或过长，请重新说。")
        try:
            said = await asyncio.to_thread(runtime.voice.transcribe, wav)
        except VoiceError as exc:
            LOGGER.warning("speech recognition failed: %s", exc)
            return {"heard": "", "reply": "语音识别超时了，请再说一次，或者直接打字。", "command": None, "error": True}
    if not said:
        return {"heard": "", "reply": "没听清，可以再说一次吗？", "command": None}
    if looks_garbled(said):
        return {"heard": said, "reply": "没听清，可以再说一次吗？", "command": None}
    teacher = runtime.teacher
    library = teacher.store.names()
    has_draft = teacher.status()["draft"] is not None
    # "停" never waits for a model.
    quick = parse(said, library, has_draft)
    if quick is not None and quick.kind == "stop":
        return {"heard": said, "reply": await asyncio.to_thread(runtime.commands.run, quick), "command": "stop"}
    if quick is not None and quick.kind == "unfollow":
        reply, command = await asyncio.to_thread(_act, runtime, Intent("stop_looking", ""))
        if runtime.voice is not None:
            runtime.voice.remember(said, reply)
        return {"heard": said, "reply": reply, "command": command}
    if quick is not None:
        await asyncio.to_thread(_quiet_follow, runtime)
    # Nor does playing back what was just recorded: the model kept asking "which one?".
    if runtime.voice is None or (quick is not None and quick.kind == "play_draft"):
        if quick is None:
            return {"heard": said, "reply": "语音服务未就绪，只能听懂固定的说法。", "command": None}
        try:
            reply = await asyncio.to_thread(runtime.commands.run, quick)
        except RobotError as exc:
            reply = str(exc)
        if runtime.voice is not None:
            runtime.voice.remember(said, reply)
        return {"heard": said, "reply": reply, "command": quick.kind}
    try:
        try:
            away = await asyncio.to_thread(runtime.commands.offsets_from_home)
        except Exception:  # a flaky servo read must not cost the whole turn
            away = None
        intent = await asyncio.to_thread(
            runtime.voice.understand, said, library, has_draft, away, runtime.teacher.teaching,
            runtime.game.playing,
        )
        LOGGER.info("voice: %s %s", intent.tool, intent.args)
        reply, command = await asyncio.to_thread(_act, runtime, intent)
    except Exception as exc:
        LOGGER.warning("voice turn failed: %s", exc)
        return {"heard": said, "reply": short_error(exc), "command": None, "error": True}
    return {"heard": said, "reply": reply, "command": command}


VOICE_COMMANDS = {
    "record_new_action": "record",
    "play_new_action": "play_draft",
    "discard_new_action": "discard",
}


# These leave the arm somewhere on purpose; gestures and recordings end where they began.
STAYS_THERE = ("move", "move_gripper", "turn_servo", "go_home", "go_back", "see_and_act", "find_object")
# "回到原位" may name one part of the arm.
PARTS = {
    "base": ["shoulder_pan"], "upper_arm": ["shoulder_lift"], "forearm": ["elbow_flex"],
    "wrist": ["wrist_flex"], "wrist_roll": ["wrist_roll"],
}


def make_see_act(runtime: "Runtime", llm) -> SeeActLoop:
    commands, gaze = runtime.commands, Gaze(runtime.arm)

    def move(offsets: dict) -> None:
        if commands.home is None:
            commands.home = runtime.arm.positions()
        commands.move_and_wait(gaze.split(offsets))

    def view_angles() -> tuple[float, float]:
        now = runtime.arm.positions()
        return runtime.arm.to_degrees("shoulder_pan", now["shoulder_pan"]), gaze.pitch(now)

    return SeeActLoop(
        runtime.voice.client,
        llm.vision_model,
        frame=runtime.camera.jpeg,
        pose=commands.pose_text,
        move=move,
        stopped=lambda: runtime.arm.stopped,
        pointing=lambda: measure_pointing(runtime.settings.root),
        angles=view_angles,
    )


def make_finder(runtime: "Runtime", llm) -> ObjectFinder:
    arm = runtime.arm
    gaze = Gaze(arm)  # only to read the angle; loop.move shares the turn out

    def angles() -> dict[str, float]:
        """Degrees from the saved face_home pose (straight ahead, at the person)."""
        now = arm.positions()
        anchor = arm.poses.load().get("face_home") or {}
        home = {j: anchor.get(j, 0.0) for j in now}
        return {
            "shoulder_pan": arm.to_degrees("shoulder_pan", now["shoulder_pan"] - home["shoulder_pan"]),
            "wrist_flex": gaze.pitch(now) - gaze.pitch(home),
        }

    loop = runtime.see_act
    return ObjectFinder(
        runtime.voice.client,
        llm.vision_model,
        frame=loop.frame,
        angles=angles,
        move=loop.move,
        stopped=loop.stopped,
    )


def measure_pointing(root) -> dict:
    """Finger direction in the camera image, from the hand model (perception venv)."""
    import json
    import os
    import subprocess

    python = find_perception_python(root)
    if python is None:
        return {"found": False}
    env = dict(os.environ, PYTHONPATH=str(root), PYTHONIOENCODING="utf-8")
    try:
        done = subprocess.run(
            [str(python), "-m", "jarvis.perception.point_dir"],
            cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=30,
        )
    except subprocess.TimeoutExpired:
        return {"found": False}
    for line in reversed(done.stdout.splitlines()):
        if line.startswith("{"):
            result = json.loads(line)
            LOGGER.info("finger direction: %s", result)
            return result
    return {"found": False}


GAME_STEPS = {
    "play_tictactoe": "好，来一盘井字棋。",
    "tictactoe_moved": "好，我看看。",
    "draw_tictactoe_board": "好，我画个棋盘。",
    "test": "试画一个叉。",
    "rehearse": "先在纸上方空走一遍。",
    "relook": "换成现在的姿势看棋盘。",
}


def _game_step(runtime: Runtime, step: str, me_first: bool = False) -> tuple[str, str]:
    """Run one tic-tac-toe step in the background; the page follows its notes."""
    game = runtime.game
    if runtime.see_act is None:
        raise RobotError("语音服务还没准备好，暂时不能下棋。")
    if runtime.see_act.running or runtime.commands.moving:
        raise RobotError("还在做上一个动作，请稍等，或者说“停”。")
    game._require_ready()
    if runtime.face_follow is not None:
        runtime.face_follow.pause()  # the arm belongs to the board until “看着我”
    if runtime.arm.status().get("smooth_tracking"):
        runtime.arm.stop_smooth_tracking()
    run = {
        "play_tictactoe": lambda note: game.start(me_first, note),
        "tictactoe_moved": game.human_moved,
        "draw_tictactoe_board": game.draw_grid,
        "test": game.test_cross,
        "rehearse": game.rehearse,
        "relook": game.relook,
    }[step]

    def done(final: str) -> None:
        if runtime.voice is not None:
            runtime.voice.remember("（井字棋）", final)

    runtime.see_act.start("井字棋", on_done=done, runner=lambda _task, note: run(note))
    return GAME_STEPS[step], "see_act"


class GameRequest(BaseModel):
    corner: int = Field(default=0, ge=0, le=3)
    delta: float = Field(default=0.0, ge=-1.0, le=1.0)
    points: list[tuple[float, float]] = Field(default_factory=list, max_length=4)
    me_first: bool = False


@app.get("/tictactoe", include_in_schema=False)
async def tictactoe_page() -> FileResponse:
    return FileResponse(WEB_DIR / "tictactoe.html", headers={"Cache-Control": "no-store"})


@app.get("/api/tictactoe")
async def tictactoe_state(request: Request) -> dict:
    runtime = runtime_from_request(request)
    status = runtime.arm.status()
    return {
        **runtime.game.status(),
        "stopped": bool(status.get("stopped")),
        "run": runtime.see_act.snapshot() if runtime.see_act else None,
    }


@app.post("/api/tictactoe/{action}")
async def tictactoe_action(action: str, body: GameRequest, request: Request) -> dict:
    runtime = runtime_from_request(request)
    try:
        message = await asyncio.to_thread(_game_action, runtime, action, body)
    except RobotError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("tic-tac-toe %s failed", action)
        raise HTTPException(status_code=503, detail=short_error(exc)) from exc
    return {"message": message, **runtime.game.status()}


def _game_action(runtime: Runtime, action: str, body: GameRequest) -> str:
    game, arm = runtime.game, runtime.arm
    steps = {
        "start": "play_tictactoe", "moved": "tictactoe_moved", "grid": "draw_tictactoe_board",
        "test": "test", "rehearse": "rehearse", "relook": "relook",
    }
    if action in steps:
        return _game_step(runtime, steps[action], body.me_first)[0]
    if action == "adjust":
        return f"笔尖高度 {game.adjust(body.delta):+.0f} 毫米。"
    if action == "image":
        game.set_image(body.points)
        return "记住了。"
    if action in ("corner", "look"):
        return game.teach("look" if action == "look" else str(body.corner))
    if action == "forget":
        if runtime.see_act is not None and runtime.see_act.running:
            raise RobotError("还在做上一个动作，请稍等，或者说“停”。")
        game.forget()
        return "清空了，从 1 号角重新标。"
    if action == "hold":
        arm.finish_guiding()
        return "锁住了，可以松手。"
    if action == "relax":
        if arm.guiding:
            return "已经放松了。"
        if _busy(runtime):
            raise RobotError("机械臂正忙或已停止，请先等它停下或点恢复。")
        _quiet_follow(runtime)
        if runtime.face_follow is not None:
            runtime.face_follow.pause()
        if arm.grip_goal is None and not arm.grip()["held"]:
            raise RobotError("夹爪里没有笔，请先放好笔。")
        arm.start_guiding()
        return "放松了，扶着它移动。夹爪还夹着笔。"
    raise RobotError("没有这个操作。")


def number(value) -> float:
    """A model's number argument; 0 when it is missing or not a number."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


_BEND = {"forward": 1, "down": 1, "back": -1, "up": -1}
SERVO_SIGNS = {
    1: {"right": 1, "clockwise": 1, "left": -1, "counterclockwise": -1},
    2: _BEND, 3: _BEND, 4: _BEND,
    5: {"clockwise": 1, "right": 1, "counterclockwise": -1, "left": -1},
    6: {"open": 1, "close": -1},
}
SHIFTS = {"up": (0, 1), "down": (0, -1), "forward": (1, 1), "back": (1, -1), "left": (2, 1), "right": (2, -1)}


def shift_of(moves) -> list[float]:
    """[{"direction": "back", "cm": 20}, ...] -> [up, forward, left] in cm."""
    total = [0.0, 0.0, 0.0]
    for move in moves if isinstance(moves, list) else []:
        if isinstance(move, dict) and move.get("direction") in SHIFTS:
            axis, sign = SHIFTS[move["direction"]]
            total[axis] += sign * abs(number(move.get("cm")))
    return total


def _act(runtime: Runtime, intent) -> tuple[str, str | None]:
    """Run one understood intent. Returns (what to say, command kind)."""
    commands = runtime.commands
    name = str(intent.args.get("name", "")).strip()
    follower = runtime.face_follow
    if intent.tool == "look_at_me":
        if follower is not None and follower.running:
            follower.resume()
            if follower.searching:
                return (intent.say or "我在找你。"), "follow"
            if not face_visible():
                if runtime.arm.status().get("smooth_tracking"):
                    runtime.arm.stop_smooth_tracking()
                follower.searching = True
                threading.Thread(
                    target=search_for_face,
                    args=(follower, commands.move_and_wait),
                    kwargs={"stopped": lambda: not follower.wanted or bool(runtime.arm.status().get("stopped")), "level": commands.level},
                    daemon=True,
                ).start()
                return "我找找你在哪。", "follow"
            return (intent.say or "好，我看着你。"), "follow"
        intent = type(intent)("see_and_act", intent.say, {"task": "看着我，把我的脸放到画面中间"})
    if intent.tool == "stop_looking":
        if follower is not None:
            follower.pause()
            if runtime.arm.status().get("smooth_tracking"):
                runtime.arm.stop_smooth_tracking()
        return (intent.say or "好，我不盯着你了。"), "unfollow"
    if intent.tool != "reply":
        _quiet_follow(runtime)
        if follower is not None and intent.tool in STAYS_THERE:
            follower.pause()  # sent somewhere: stay until “看着我”, do not turn back unasked
    if intent.tool in STAYS_THERE and intent.tool != "go_back" and not commands.moving:
        commands.mark()
    if intent.tool in VOICE_COMMANDS:
        kind = VOICE_COMMANDS[intent.tool]
        message = commands.run(Command(kind))
        return (message if kind == "record" else intent.say or message), kind
    if intent.tool == "start_hand_teach":
        if runtime.teacher.teaching:
            return "已经在手把手示教了，教完说“好了”。", None
        if commands.moving:
            raise RobotError("还在做上一个动作，请稍等。")
        runtime.teacher.start()
        return (intent.say or "我已经卸力了，请扶好我，教完说“好了”。"), "teach"
    if intent.tool == "finish_hand_teach":
        result = runtime.teacher.stop_to_draft()
        return f"{result['message']}说“播放”看看，或者说“这个叫××”记下来。", "teach_done"
    if intent.tool == "save_new_action":
        if runtime.teacher.teaching:
            runtime.teacher.stop_to_draft()
        message = commands.run(Command("save", clean_name(name or "新动作")))
        return message, "save"
    if intent.tool == "play_action":
        library = runtime.teacher.store.names()
        if name not in library:
            close = [skill for skill in library if skill in name or name in skill]
            if len(close) != 1:
                known = "、".join(library) or "空"
                return f"动作库里没有“{name}”。现在有：{known}。", None
            name = close[0]
        commands.run(Command("play", name))
        return (intent.say or f"好，做“{name}”。"), "play"
    if intent.tool == "perform_motion":
        commands.perform(intent.args.get("keyframes") or [])
        return (intent.say or "好。"), "perform"
    if intent.tool == "go_home":
        commands.go_home(PARTS.get(str(intent.args.get("part"))))
        return (intent.say or "好，回到原位。"), "move"
    if intent.tool == "go_back":
        if not commands.go_back(PARTS.get(str(intent.args.get("part")))):
            return "我没有更早的位置可以回了，可以说“回到原位”。", None
        return (intent.say or "好，回到刚才的位置。"), "move"
    if intent.tool == "move":
        offsets = directions_to_joints(intent.args.get("offsets") or {})
        if not offsets:
            return "没听明白要往哪边动，可以说“向左转 20 度”。", None
        commands.move(offsets)
        return (intent.say or "好。"), "move"
    if intent.tool in ("move_gripper", "turn_servo") and runtime.see_act is not None and runtime.see_act.running:
        raise RobotError("还在做上一个动作，请稍等，或者说“停”。")
    if intent.tool == "move_gripper":
        return commands.move_gripper(*shift_of(intent.args.get("moves"))), "move"
    if intent.tool == "turn_servo":
        servo = round(number(intent.args.get("servo")))
        direction, degrees = str(intent.args.get("direction")), abs(number(intent.args.get("degrees")))
        sign = SERVO_SIGNS.get(servo, {}).get(direction)
        if sign is None or degrees < 0.5:
            return "没听明白是几号舵机、往哪边转，可以说“2 号舵机往后转 20 度”。", None
        if servo < 6:
            return commands.turn_servo(servo, sign * degrees), "move"
        intent = type(intent)("release" if sign > 0 else "grip", "", {})
    if intent.tool in ("play_tictactoe", "tictactoe_moved", "draw_tictactoe_board"):
        return _game_step(runtime, intent.tool, intent.args.get("first") == "me")
    if intent.tool in ("grip", "release"):
        if commands.moving or (runtime.see_act is not None and runtime.see_act.running):
            raise RobotError("还在做上一个动作，请稍等，或者说“停”。")
        result = runtime.arm.grip() if intent.tool == "grip" else runtime.arm.release()
        return ("好，松开了。" if intent.tool == "release" else result["message"]), "gripper"
    if intent.tool == "find_object":
        target = str(intent.args.get("target") or "").strip()
        if not target:
            return "要我找什么？", None
        if runtime.finder is None:
            return "看画面的功能还没准备好。", None
        if follower is not None and follower.searching:
            return "我正在找你，等我一下。", None
        if commands.moving:
            raise RobotError("还在做上一个动作，请稍等，或者说“停”。")

        def found(final: str) -> None:
            runtime.voice.remember(f"（帮用户找：{target}）", final)

        runtime.see_act.start(target, on_done=found, runner=runtime.finder.find)
        return f"好，我找找{target}。", "see_act"
    if intent.tool == "see_and_act":
        if runtime.see_act is None:
            return "看画面的功能还没准备好。", None
        if runtime.arm.status().get("smooth_tracking"):
            raise RobotError("跟踪还在运行，请先停止跟踪。")
        task = str(intent.args.get("task") or "").strip() or "看看画面里有什么"
        voice = runtime.voice
        runtime.see_act.start(task, on_done=lambda final: voice.remember(f"（看着画面做：{task}）", final))
        return (intent.say or "我看看。"), "see_act"
    return intent.say or "嗯。", None


@app.get("/api/voice/state")
async def voice_state(request: Request) -> dict:
    runtime = runtime_from_request(request)
    return {
        "ready": runtime.voice is not None,
        "error": runtime.agent_error,
        "moving": runtime.commands.moving,
        "motion_error": runtime.commands.last_error,
        "see_act": runtime.see_act.snapshot() if runtime.see_act else None,
        "face_follow": runtime.face_follow.status() if runtime.face_follow else None,
    }


@app.post("/api/stop")
async def stop(request: Request) -> dict:
    """Latched stop that keeps torque on and holds the current pose."""
    runtime = runtime_from_request(request)
    await asyncio.to_thread(runtime.arm.halt)
    return {"ok": True, "message": "已停止，机械臂保持当前位置。"}


@app.post("/api/estop")
async def estop(request: Request) -> dict:
    """Latched stop that removes torque. Loaded joints will drop."""
    runtime = runtime_from_request(request)
    await asyncio.to_thread(runtime.arm.emergency_stop)
    return {"ok": True, "message": "急停已触发，已卸力。"}


@app.post("/api/resume")
async def resume(request: Request) -> dict:
    runtime = runtime_from_request(request)
    async with runtime.servo_lock:
        try:
            result = await asyncio.to_thread(runtime.arm.resume_from_emergency)
        except RobotError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.warning("resume failed: %s", exc)
            raise HTTPException(status_code=503, detail=short_error(exc)) from exc
    return result


@app.post("/api/servo")
async def servo(request: Request, correction: ServoCorrection) -> dict:
    runtime = runtime_from_request(request)
    allowed = {"shoulder_pan", "shoulder_lift", "wrist_flex"}
    if not set(correction.deltas).issubset(allowed):
        raise HTTPException(status_code=400, detail="视觉伺服只允许规定的关节。")
    if any(abs(float(value)) > 6.0 for value in correction.deltas.values()):
        raise HTTPException(status_code=400, detail="单次视觉伺服修正不能超过 6°。")

    async with runtime.servo_lock:
        now = time.monotonic()
        if now - runtime.last_servo_command_s < 0.12:
            raise HTTPException(status_code=429, detail="视觉伺服命令过密。")
        try:
            result = await asyncio.to_thread(runtime.arm.move_joints, correction.deltas)
        except RobotError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        runtime.last_servo_command_s = time.monotonic()
    return result


@app.post("/api/servo/smooth")
async def servo_smooth(request: Request, correction: ServoCorrection, follow: str | None = None) -> dict:
    runtime = runtime_from_request(request)
    follower = runtime.face_follow
    if follower is not None:
        # Only 小贾's own face follower steers, and only while it is idle.
        if follow != follower.token or not follower.allowed():
            if runtime.arm.status().get("smooth_tracking") and not follower.allowed():
                await asyncio.to_thread(runtime.arm.stop_smooth_tracking)
            return {"ok": True, "ignored": True}
    allowed = {"shoulder_pan", "shoulder_lift", "wrist_flex"}
    if not set(correction.deltas).issubset(allowed):
        raise HTTPException(status_code=400, detail="平滑伺服只允许规定的关节。")
    if any(abs(float(value)) > 6.0 for value in correction.deltas.values()):
        raise HTTPException(status_code=400, detail="单次平滑目标不能超过 6°。")

    async with runtime.servo_lock:
        now = time.monotonic()
        if now - runtime.last_smooth_command_s < 0.04:
            raise HTTPException(status_code=429, detail="平滑目标更新过密。")
        try:
            result = await asyncio.to_thread(
                runtime.arm.update_smooth_target,
                correction.deltas,
            )
        except RobotError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        runtime.last_smooth_command_s = time.monotonic()
    return result


@app.get("/api/poses")
async def poses(request: Request) -> dict:
    runtime = runtime_from_request(request)
    return {"poses": runtime.arm.poses.names()}


@app.post("/api/poses/{pose_name}")
async def save_pose(request: Request, pose_name: str) -> dict:
    runtime = runtime_from_request(request)
    try:
        pose = await asyncio.to_thread(runtime.arm.save_current_pose, pose_name)
    except RobotError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "name": pose_name, "pose": pose}


async def _skill_call(func, *args):
    try:
        return await asyncio.to_thread(func, *args)
    except RobotError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/skills")
async def skills(request: Request) -> dict:
    return runtime_from_request(request).teacher.status()


@app.post("/api/skills/teach/start")
async def teach_start(request: Request) -> dict:
    """Remove torque and record a hand-guided demonstration."""
    runtime = runtime_from_request(request)
    async with runtime.servo_lock:
        return await _skill_call(runtime.teacher.start)


@app.post("/api/skills/teach/stop")
async def teach_stop(request: Request, body: SkillName) -> dict:
    runtime = runtime_from_request(request)
    async with runtime.servo_lock:
        return await _skill_call(runtime.teacher.stop, body.name)


@app.post("/api/skills/teach/cancel")
async def teach_cancel(request: Request) -> dict:
    runtime = runtime_from_request(request)
    async with runtime.servo_lock:
        return await _skill_call(runtime.teacher.cancel)


@app.post("/api/skills/imitate")
async def imitate(request: Request, body: WatchedMotion) -> dict:
    """Save a skill from a watched hand motion. No arm motion happens here."""
    from .imitation import HandSample

    runtime = runtime_from_request(request)
    samples = [HandSample(s.t, s.dx, s.dy, s.droll) for s in body.samples]
    async with runtime.servo_lock:
        return _remember_recording(runtime, await _skill_call(
            runtime.teacher.learn_from_watching, body.name, samples, body.hand_ratio, body.draft
        ))


@app.post("/api/skills/imitate-grip")
async def imitate_grip(request: Request, body: WatchedGripMotion) -> dict:
    """Keep a draft from watched fingers opening and closing. No arm motion happens here."""
    runtime = runtime_from_request(request)
    async with runtime.servo_lock:
        return _remember_recording(runtime, await _skill_call(
            runtime.teacher.learn_grip_from_watching, [(s.t, s.open) for s in body.samples]
        ))


def _remember_recording(runtime: Runtime, result: dict) -> dict:
    """So the model knows what "刚才那个" is."""
    if runtime.voice is not None:
        runtime.voice.remember("（用户做示范，你在看）", result["message"])
    return result


@app.post("/api/skills/imitate-arm")
async def imitate_arm(request: Request, body: WatchedArmMotion) -> dict:
    """Save a skill from a watched arm motion. No arm motion happens here."""
    from .imitation import ArmSample

    runtime = runtime_from_request(request)
    samples = [ArmSample(s.t, s.dshoulder, s.delbow, s.dwrist) for s in body.samples]
    async with runtime.servo_lock:
        return _remember_recording(runtime, await _skill_call(
            runtime.teacher.learn_arm_from_watching,
            body.name,
            samples,
            body.visible_ratio,
            body.side,
            body.mirror,
            body.draft,
        ))


@app.post("/api/skills/draft/play")
async def draft_play(request: Request, body: SkillPlay | None = None) -> dict:
    runtime = runtime_from_request(request)
    speed = body.speed if body else 1.0
    async with runtime.servo_lock:
        return await _skill_call(runtime.teacher.play_draft, speed)


@app.post("/api/skills/draft/save")
async def draft_save(request: Request, body: SkillName) -> dict:
    return await _skill_call(runtime_from_request(request).teacher.save_draft, body.name)


@app.post("/api/skills/draft/discard")
async def draft_discard(request: Request) -> dict:
    return await _skill_call(runtime_from_request(request).teacher.discard_draft)


@app.get("/api/skills/watch")
async def watch_status(request: Request) -> dict:
    return runtime_from_request(request).watcher.status()


@app.post("/api/skills/watch")
async def watch_start(request: Request, body: WatchRequest) -> dict:
    """Start watching the operator (hand or arm) and save a skill. No motion."""
    runtime = runtime_from_request(request)
    if runtime.teacher.teaching:
        raise HTTPException(status_code=409, detail="示教中不能同时观察。")
    await asyncio.to_thread(_quiet_follow, runtime)
    if runtime.arm.status().get("smooth_tracking"):
        raise HTTPException(status_code=409, detail="跟踪还在运行，摄像头会动。请先停止跟踪。")
    try:
        name = clean_name(body.name)
        return runtime.watcher.start(name, body.mode)
    except RobotError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/skills/{skill_name}/play")
async def play_skill(request: Request, skill_name: str, body: SkillPlay | None = None) -> dict:
    runtime = runtime_from_request(request)
    speed = body.speed if body is not None else 0.5
    async with runtime.servo_lock:
        return await _skill_call(runtime.teacher.play, skill_name, speed)


@app.post("/api/history/reset")
async def reset_history(request: Request) -> dict:
    runtime = runtime_from_request(request)
    if runtime.agent is not None:
        runtime.agent.reset_history()
    return {"ok": True}

