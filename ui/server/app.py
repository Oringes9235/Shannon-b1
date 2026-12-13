#!/usr/bin/env python
"""
Shannon-b1 Web API 后端
提供 REST API 和 WebSocket 用于远程监控
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import asyncio
import json
import uuid
import threading
from datetime import datetime
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from pydantic import BaseModel

from model_manager import ModelManager
from training_worker import TrainingWorker
from src.utils import Conversation, SIMPLE_TEMPLATE, get_template_by_name


# 请求/响应模型
class GenerateRequest(BaseModel):
    """
    文本生成请求数据模型
    定义了文本生成所需的各种参数配置
    """
    prompt: str
    system_prompt: Optional[str] = None  # 系统提示词，可选
    max_tokens: int = 100
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.15


class TrainRequest(BaseModel):
    """
    模型训练请求数据模型
    定义了模型训练所需的超参数配置
    """
    tokenizer: str = "char"
    vocab_size: int = 200
    d_model: int = 128
    num_layers: int = 3
    epochs: int = 30
    batch_size: int = 32
    seq_len: int = 64
    lr: float = 0.0005
    dropout: float = 0.3
    weight_decay: float = 0.1
    patience: int = 10  # 早停耐心值
    num_heads: int = 8  # 注意力头数
    grad_accum: int = 1  # 梯度累积步数
    warmup_steps: int = 1000  # 学习率预热步数


# 全局状态
model_manager = ModelManager()
training_worker = None
websocket_connections = []
main_event_loop = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理器
    在应用启动时初始化事件循环，在关闭时停止训练工作进程
    
    Args:
        app: FastAPI应用实例
    """
    print("Starting Shannon-b1 Web Server...")
    global main_event_loop
    try:
        main_event_loop = asyncio.get_event_loop()
    except Exception:
        main_event_loop = None
    yield
    print("Shutting down Shannon-b1 Web Server...")
    if training_worker:
        training_worker.stop()


app = FastAPI(lifespan=lifespan, title="Shannon-b1 API", version="1.0.0")

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# WebSocket 连接管理
class ConnectionManager:
    """
    WebSocket连接管理器
    负责管理所有活跃的WebSocket连接，并支持消息广播功能
    """

    def __init__(self):
        """初始化连接管理器"""
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        """
        建立新的WebSocket连接
        
        Args:
            websocket: WebSocket连接对象
        """
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        """
        断开指定的WebSocket连接
        
        Args:
            websocket: WebSocket连接对象
        """
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        """
        向所有活跃连接广播消息
        
        Args:
            message: 要广播的消息字典
        """
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                pass


manager = ConnectionManager()


def broadcast_training_update(data: dict):
    """
    广播训练更新消息到所有WebSocket连接
    支持跨线程安全调用，自动处理事件循环调度
    
    Args:
        data: 包含训练状态更新的数据字典
    """
    # run-safe broadcast: if called from background thread, schedule on main event loop
    try:
        loop = asyncio.get_running_loop()
        # we're in event loop thread — safe to create task
        loop.create_task(manager.broadcast(data))
    except RuntimeError:
        # not in event loop (likely called from training thread) — use run_coroutine_threadsafe if main loop available
        if main_event_loop and main_event_loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(manager.broadcast(data), main_event_loop)
            except Exception:
                pass
        else:
            # fallback: attempt to create a new task (may fail if no loop)
            try:
                asyncio.create_task(manager.broadcast(data))
            except Exception:
                pass


# API 路由
@app.get("/api/status")
async def get_status():
    """
    获取服务器整体状态信息
    返回模型加载状态、训练状态等系统信息
    
    Returns:
        dict: 包含服务器状态信息的字典
    """
    return {
        "status": "running",
        "model_loaded": model_manager.is_loaded(),
        "model_info": model_manager.get_info(),
        "training_active": training_worker is not None and training_worker.is_running,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/model/info")
async def get_model_info():
    """
    获取当前加载模型的详细信息
    
    Returns:
        dict: 模型信息字典
    """
    return model_manager.get_info()


@app.post("/api/model/load")
async def load_model(model_path: str = "../../checkpoints/shannon_b1.pt"):
    """
    加载指定路径的模型文件
    
    Args:
        model_path: 模型文件路径，默认为"../../checkpoints/shannon_b1.pt"
        
    Returns:
        dict: 加载结果信息
        
    Raises:
        HTTPException: 当模型文件不存在或加载失败时抛出异常
    """
    try:
        success = model_manager.load_model(model_path)
        if success:
            return {"success": True, "message": f"Model loaded from {model_path}", "info": model_manager.get_info()}
        else:
            raise HTTPException(status_code=404, detail=f"Failed to load model from {model_path}")
    except HTTPException:
        # HTTPException（如上面的 404）应原样返回，避免被下面的兜底逻辑吞掉 detail
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/generate")
async def generate(request: GenerateRequest):
    """
    根据给定提示生成文本内容（非流式）
    
    Args:
        request: 包含生成参数的GenerateRequest对象
        
    Returns:
        dict: 生成结果信息
        
    Raises:
        HTTPException: 当没有加载模型或生成过程出现错误时抛出异常
    """
    if not model_manager.is_loaded():
        raise HTTPException(status_code=400, detail="No model loaded. Please load a model first.")
    
    try:
        result = model_manager.generate(
            prompt=request.prompt,
            system_prompt=request.system_prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty
        )
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/generate/stream")
async def generate_stream(request: GenerateRequest):
    """
    流式生成文本内容（SSE）
    
    Args:
        request: 包含生成参数的GenerateRequest对象
        
    Returns:
        StreamingResponse: SSE流式响应
        
    Raises:
        HTTPException: 当没有加载模型或生成过程出现错误时抛出异常
    """
    if not model_manager.is_loaded():
        raise HTTPException(status_code=400, detail="No model loaded. Please load a model first.")
    
    async def event_generator():
        """生成SSE事件流 - 使用异步生成器确保实时推送"""
        import asyncio
        import sys
        import time
        
        try:
            # 获取同步生成器
            sync_generator = model_manager.generate_stream(
                prompt=request.prompt,
                system_prompt=request.system_prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty
            )
            
            # 逐个yield数据，每次yield后让出控制权
            for chunk in sync_generator:
                # 格式化为SSE格式
                data_line = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                
                # Yield数据给客户端
                yield data_line
                
                # 强制刷新stdout（用于调试）
                sys.stdout.flush()
                
                # 如果是最后一个chunk，发送完成信号
                if chunk.get("is_complete", False):
                    yield f"data: {json.dumps({'type': 'complete'}, ensure_ascii=False)}\n\n"
                    break
                    
                # 关键修复：添加微小的异步延迟，确保事件循环有机会推送数据
                # 这防止了Python生成器一次性执行完所有迭代
                await asyncio.sleep(0)
                
        except Exception as e:
            import traceback
            error_msg = f"{str(e)}\n{traceback.format_exc()}"
            print(f"[ERROR] Stream generation failed: {error_msg}")
            error_chunk = {
                "type": "error",
                "error": str(e)
            }
            yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用nginx缓冲
            "Transfer-Encoding": "chunked",  # 使用分块传输编码
            "Access-Control-Allow-Origin": "*"  # CORS支持
        }
    )


@app.post("/api/train/start")
async def start_training(request: TrainRequest, background_tasks: BackgroundTasks):
    """
    开始模型训练任务
    
    Args:
        request: 包含训练配置参数的TrainRequest对象
        background_tasks: FastAPI后台任务管理器
        
    Returns:
        dict: 训练启动结果信息
        
    Raises:
        HTTPException: 当已有训练任务在进行中时抛出异常
    """
    global training_worker
    
    if training_worker and training_worker.is_running:
        raise HTTPException(status_code=400, detail="Training already in progress")
    
    training_worker = TrainingWorker(
        config=request.dict(),
        callback=broadcast_training_update
    )
    
    background_tasks.add_task(training_worker.run)
    
    return {"success": True, "message": "Training started"}


@app.post("/api/train/stop")
async def stop_training():
    """
    停止正在进行的训练任务
    
    Returns:
        dict: 停止操作的结果信息
    """
    global training_worker
    
    if training_worker:
        training_worker.stop()
        return {"success": True, "message": "Training stop requested"}
    return {"success": False, "message": "No active training"}


@app.get("/api/train/status")
async def get_training_status():
    """
    获取当前训练任务的状态信息
    
    Returns:
        dict: 训练状态信息，包括是否运行、进度和损失值等
    """
    if training_worker:
        return training_worker.get_status()
    return {"is_running": False, "progress": 0, "current_loss": None}


@app.get("/api/checkpoints")
async def list_checkpoints():
    """
    列出所有可用的模型检查点文件
    
    Returns:
        list: 按修改时间排序的检查点信息列表
    """
    import glob
    
    # 获取项目根目录（server 目录的上两级）
    server_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(server_dir))
    checkpoints_dir = os.path.join(project_root, "checkpoints")
    
    # 如果检查点目录不存在，返回空列表
    if not os.path.exists(checkpoints_dir):
        return []
    
    checkpoints = []
    for path in glob.glob(os.path.join(checkpoints_dir, "*.pt")):
        name = os.path.basename(path)
        size = os.path.getsize(path) / 1024 / 1024
        mtime = os.path.getmtime(path)
        checkpoints.append({
            "name": name,
            "path": path,
            "size_mb": round(size, 2),
            "modified": datetime.fromtimestamp(mtime).isoformat()
        })
    
    # 按修改时间倒序排序（最新的在前）
    return sorted(checkpoints, key=lambda x: x["modified"], reverse=True)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket端点用于实时监控和通信
    处理客户端连接并维持长连接以接收实时更新
    
    Args:
        websocket: WebSocket连接对象
    """
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            # 处理客户端消息
            if data == "ping":
                await websocket.send_json({"type": "pong", "timestamp": datetime.now().isoformat()})
    except WebSocketDisconnect:
        manager.disconnect(websocket)


@app.get("/")
async def root():
    """
    根路径API端点
    返回API服务基本信息
    
    Returns:
        dict: 服务信息字典
    """
    return {"message": "Shannon-b1 API Server", "docs": "/docs"}


@app.get("/api/system/stats")
async def get_system_stats():
    """
    获取系统资源使用情况
    
    Returns:
        dict: 包含CPU、内存、GPU和磁盘使用率的字典
    """
    stats = {
        "cpu_percent": None,
        "memory_percent": None,
        "gpu_memory": None,
        "disk_usage": None
    }
    
    if not PSUTIL_AVAILABLE:
        return stats
    
    try:
        # CPU使用率
        stats["cpu_percent"] = psutil.cpu_percent(interval=0.5)
        
        # 内存使用率
        memory = psutil.virtual_memory()
        stats["memory_percent"] = memory.percent
        
        # GPU显存使用率（如果有）
        try:
            import torch
            if torch.cuda.is_available():
                gpu_memory_allocated = torch.cuda.memory_allocated()
                gpu_memory_total = torch.cuda.get_device_properties(0).total_memory
                stats["gpu_memory"] = round((gpu_memory_allocated / gpu_memory_total) * 100, 2)
        except Exception:
            pass
        
        # 磁盘使用率
        disk = psutil.disk_usage('/')
        stats["disk_usage"] = disk.percent
        
    except Exception as e:
        print(f"Failed to get system stats: {e}")
    
    return stats


# ============================================================
# 多轮对话管理 API
# ============================================================

# 服务端对话存储 (conversation_id -> Conversation)
conversations: Dict[str, Conversation] = {}


@app.post("/api/conv/create")
async def create_conversation(
    system_prompt: Optional[str] = None,
    template: str = "simple",
    max_context: int = 4096
):
    """
    创建一个新的对话会话

    Args:
        system_prompt: 系统提示词，用于设定模型角色或行为准则
        template: 对话模板名称 (simple / chatml / llama3)
        max_context: 最大上下文长度（字符数），超过自动截断

    Returns:
        dict: 包含 conversation_id 和对话初始状态
    """
    try:
        conv_template = get_template_by_name(template)
    except Exception:
        raise HTTPException(status_code=400, detail=f"Unknown template: {template}")

    conv_id = str(uuid.uuid4())[:8]
    conv = Conversation(
        system_prompt=system_prompt,
        template=conv_template,
        max_context_length=max_context,
    )
    conversations[conv_id] = conv

    return {
        "success": True,
        "conversation_id": conv_id,
        "system_prompt": system_prompt,
        "template": template,
        "message_count": len(conv),
    }


@app.get("/api/conv/{conv_id}")
async def get_conversation(conv_id: str):
    """
    获取指定对话的完整信息

    Args:
        conv_id: 对话ID

    Returns:
        dict: 对话的完整状态
    """
    conv = conversations.get(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail=f"Conversation not found: {conv_id}")
    return {
        "success": True,
        "conversation": conv.to_dict(),
    }


@app.delete("/api/conv/{conv_id}")
async def delete_conversation(conv_id: str):
    """
    删除指定对话

    Args:
        conv_id: 对话ID
    """
    if conv_id in conversations:
        del conversations[conv_id]
    return {"success": True, "message": f"Conversation {conv_id} deleted"}


@app.post("/api/conv/{conv_id}/clear")
async def clear_conversation(conv_id: str, keep_system: bool = True):
    """
    清空对话历史（可选保留系统提示词）

    Args:
        conv_id: 对话ID
        keep_system: 是否保留系统提示词，默认True
    """
    conv = conversations.get(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail=f"Conversation not found: {conv_id}")
    conv.clear(keep_system=keep_system)
    return {"success": True, "message_count": len(conv)}


@app.post("/api/conv/{conv_id}/system")
async def update_system_prompt(conv_id: str, system_prompt: str = ""):
    """
    更新对话的系统提示词

    Args:
        conv_id: 对话ID
        system_prompt: 新的系统提示词（空字符串表示清空）
    """
    conv = conversations.get(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail=f"Conversation not found: {conv_id}")
    conv.add_system(system_prompt if system_prompt else None)
    return {"success": True, "system_prompt": conv.system_prompt}


@app.get("/api/conv/list")
async def list_conversations():
    """
    列出所有活跃的对话会话

    Returns:
        list: 对话摘要列表
    """
    result = []
    for conv_id, conv in conversations.items():
        result.append({
            "conversation_id": conv_id,
            "system_prompt": conv.system_prompt,
            "message_count": len(conv),
            "user_messages": sum(1 for m in conv.messages if m.role == "user"),
            "assistant_messages": sum(1 for m in conv.messages if m.role == "assistant"),
            "total_chars": sum(len(m.content) for m in conv.messages),
        })
    return result


# ============================================================
# 多轮对话生成 API（带 conversation 参数）
# ============================================================

class ConvGenerateRequest(BaseModel):
    """
    多轮对话生成请求
    如传入 conversation_id，则使用对话历史构建 prompt，并自动更新历史
    """
    prompt: str
    conversation_id: Optional[str] = None  # 关联的对话ID（可选）
    system_prompt: Optional[str] = None    # 单轮模式下的系统提示词
    max_tokens: int = 100
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.15


@app.post("/api/conv/generate")
async def conv_generate(request: ConvGenerateRequest):
    """
    多轮对话生成（非流式）
    如果提供 conversation_id，则自动使用对话历史并更新

    Args:
        request: ConvGenerateRequest 对象

    Returns:
        dict: 生成结果 + 更新后的对话
    """
    if not model_manager.is_loaded():
        raise HTTPException(status_code=400, detail="No model loaded. Please load a model first.")

    # 获取或创建对话
    conversation = None
    if request.conversation_id:
        conversation = conversations.get(request.conversation_id)
        if not conversation:
            raise HTTPException(status_code=404,
                                detail=f"Conversation not found: {request.conversation_id}")

    try:
        result = model_manager.generate(
            prompt=request.prompt,
            system_prompt=request.system_prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            repetition_penalty=request.repetition_penalty,
            conversation=conversation,
        )
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/conv/generate/stream")
async def conv_generate_stream(request: ConvGenerateRequest):
    """
    多轮对话流式生成（SSE）
    如果提供 conversation_id，则自动使用对话历史并更新

    Args:
        request: ConvGenerateRequest 对象
    """
    if not model_manager.is_loaded():
        raise HTTPException(status_code=400, detail="No model loaded. Please load a model first.")

    # 获取或创建对话
    conversation = None
    if request.conversation_id:
        conversation = conversations.get(request.conversation_id)
        if not conversation:
            raise HTTPException(status_code=404,
                                detail=f"Conversation not found: {request.conversation_id}")

    async def event_generator():
        import asyncio
        import sys

        try:
            sync_generator = model_manager.generate_stream(
                prompt=request.prompt,
                system_prompt=request.system_prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
                conversation=conversation,
            )

            for chunk in sync_generator:
                data_line = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                yield data_line
                sys.stdout.flush()

                if chunk.get("is_complete", False):
                    yield f"data: {json.dumps({'type': 'complete'}, ensure_ascii=False)}\n\n"
                    break

                await asyncio.sleep(0)

        except Exception as e:
            import traceback
            print(f"[ERROR] Conv stream generation failed: {e}\n{traceback.format_exc()}")
            error_chunk = {"type": "error", "error": str(e)}
            yield f"data: {json.dumps(error_chunk, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "Transfer-Encoding": "chunked",
            "Access-Control-Allow-Origin": "*",
        },
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
