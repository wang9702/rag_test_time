from pydantic import BaseModel, Field
from typing import Optional, List
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi import UploadFile, File
from loguru import logger
from config import config
import threading
import pika
import time
import json


def swagger_monkey_patch(*args, **kwargs):
    return get_swagger_ui_html(
        *args, **kwargs,
        swagger_js_url="https://petstore.swagger.io/swagger-ui-bundle.js",
        swagger_css_url="https://petstore.swagger.io/swagger-ui.css")

class RabbitMQSender:
    def __init__(self, rabbitmq_config):
        self.config = rabbitmq_config
        self.credentials = pika.PlainCredentials(rabbitmq_config['user'], rabbitmq_config['password'])
        self.parameters = pika.ConnectionParameters(rabbitmq_config['host'],
                                                    rabbitmq_config['port'],
                                                    '/',
                                                    self.credentials)
        self.connection = None
        self.channel = None
        self.lock = threading.Lock()  # 添加线程锁
        self.connect()

    def connect(self):
        while True:
            try:
                self.connection = pika.BlockingConnection(self.parameters)
                self.channel = self.connection.channel()
                self.channel.queue_declare(queue=self.config['queue']['dev'], durable=True)
                self.channel.queue_declare(queue=self.config['queue']['test'], durable=True)
                self.channel.queue_declare(queue=self.config['queue']['prd'], durable=True)
                logger.info("Connected to RabbitMQ")
                break
            except pika.exceptions.AMQPConnectionError:
                logger.info("Connection failed, retrying in 1 seconds...")
                time.sleep(1)
                
    def send_message(self, result, application):
        with self.lock:  # 使用线程锁保护此部分代码
            while True:
                try:
                    self.channel.basic_publish(exchange='',
                        routing_key=self.config['queue'][application],
                        body=json.dumps(result, ensure_ascii=False),
                        properties=pika.BasicProperties(delivery_mode=2)
                    )
                    break
                except pika.exceptions.AMQPConnectionError as e:
                    logger.info("Connection lost, reconnecting...", e)
                    self.connect()
                except Exception as e:
                    logger.info(f"An error occurred: {e}")
                    time.sleep(3)

    def close_connection(self):
        if self.connection:
            self.connection.close()
            print("Connection closed")


class ModeCheckRequestBody(BaseModel):
    id: Optional[str] = Field(None, description="请求id") 
    question: str = Field(..., description="问题")

class ModeCheckResponseBody(BaseModel):
    id: Optional[str] = Field(None, description="请求id") 
    mode: str = Field(..., description="回答模式(教材内容搜索、深度思考、双通路)")


class Message(BaseModel):
    role: str = Field(..., description="角色")
    content: str = Field('', description="内容")
    
class AssistantRequestBody(BaseModel):
    id: Optional[str] = Field(None, description="请求id") 
    question: str = Field(..., description="问题")
    history: List[Message] = Field([], description="历史对话")
    project: str = Field("zyt", description="项目名称，zyt or experiment")
    application: str = Field("test", description="指定环境，dev or test or prd")
    streamOutput: bool = Field(False, description="是否流式输出")
    # enableRag: bool = Field(False, description="是否启用RAG")
    # enableThink: bool = Field(True, description="是否启用思考模型")
    answerMode: str = Field("深度思考", description="回答模式(教材内容搜索、深度思考、双通路)")
    fileList: List[str] = Field([], description="文件内容列表")
    enableThink: bool = Field(False, description="文件问答是否启用思考模型")

class Metadata(BaseModel):
    entityId: str = Field(..., description="实体id")
    bookName: str = Field(..., description="教材名")
    bookVersion: str = Field(..., description="教材版本")
    chapter: str = Field(..., description="章节号")
    chapterName: str = Field(..., description="章节名")

class Reference(BaseModel):
    metadata: Metadata = Field(..., description="元数据")
    content: str = Field(..., description="教材内容")

class AssistantResponseBody(BaseModel):
    id: Optional[str] = Field(None, description="请求id") 
    answer: str = Field(..., description="回答")
    references: List[Reference] = Field(..., description="相关教材内容")
    completed: int = Field(..., description="是否完成")


class KnowledgePoint(BaseModel):
    subKnowledgePoint: str = Field(..., description="知识点")
    errorRate: str = Field(..., description="错误率")

class AnalyseRequestBody(BaseModel):
    id: Optional[str] = Field(None, description="请求id") 
    metric: str = Field(..., description="分析类别(知识点掌握情况、教学改进建议)")
    moduleName: str = Field(..., description="模块名")
    knowledgePoints: List[KnowledgePoint] = Field(..., description="知识点列表")

class AnalyseResponseBody(BaseModel):
    id: Optional[str] = Field(None, description="请求id") 
    metric: str = Field(..., description="分析类别(知识点掌握情况、教学改进建议)")
    moduleName: str = Field(..., description="模块名")
    analysisResult: str = Field(..., description="分析结果")


class Dialogue(BaseModel):
    studentName: str = Field(..., description="学生姓名")
    time: str = Field(..., description="发言时间")
    content: str = Field(..., description="发言内容")

class PblRequestBody(BaseModel):
    id: Optional[str] = Field(None, description="请求id") 
    metric: str = Field(..., description="评分指标)")
    studentName: str = Field(..., description="学生姓名")
    dialogue: List[Dialogue] = Field(..., description="对话列表")

class PblResponseBody(BaseModel):
    id: Optional[str] = Field(None, description="请求id") 
    metric: str = Field(..., description="评分指标")
    studentName: str = Field(..., description="学生姓名")
    score: str = Field(..., description="评分")


class ExamQaRequestBody(BaseModel):
    id: Optional[str] = Field(None, description="请求id")
    bookName: str = Field('', description="教材(学科)名称")
    question: str = Field(..., description="问题")
    history: List[Message] = Field([], description="历史对话")
    project: str = Field("zyt", description="项目名称，zyt or experiment")
    application: str = Field("test", description="指定环境，dev or test or prd")
    streamOutput: bool = Field(False, description="是否流式输出")
    enableRag: bool = Field(False, description="是否启用RAG")
    enableThink: bool = Field(True, description="是否启用思考模型")

class ExamQaResponseBody(BaseModel):
    id: Optional[str] = Field(None, description="请求id") 
    answer: str = Field(..., description="回答")
    references: List[Reference] = Field(..., description="相关教材内容")
    completed: int = Field(..., description="是否完成") 


class Dialogue(BaseModel):
    question: str = Field(..., description="问题")
    answer: str = Field(..., description="回答")

class GuidedDialogueRequestBody(BaseModel):
    id: Optional[str] = Field('', description="请求id") 
    dialogues: List[Dialogue] = Field(..., description="对话内容")
    standardAnswer: str = Field(..., description="标准答案")

class GuidedDialogueResponseBody(BaseModel):
    id: Optional[str] = Field('', description="请求id") 
    isCorrect: str = Field(..., description="回答是否正确")
    prompt: str = Field(..., description="引导提示")


class GuidedDialogueAnalyseRequestBody(BaseModel):
    id: Optional[str] = Field('', description="请求id") 
    question: str = Field(..., description="选择题内容")
    standardAnswer: str = Field(..., description="标准答案")

class GuidedDialogueAnalyseResponseBody(BaseModel):
    id: Optional[str] = Field('', description="请求id") 
    analysis: str = Field(..., description="答案解析")


class QuestionBaseOnTextbookRequestBody(BaseModel):
    id: Optional[str] = Field('', description="请求id") 
    bookContent: str = Field(..., description="教材内容")
    knowledgePoints: List[str] = Field(..., description="知识点")
    customizeContent: str = Field('', description="自定义内容")
    fileList: List = Field([], description="附件内容列表")

class Question(BaseModel):
    question: str = Field(..., description="选择题内容")
    answer: str = Field(..., description="正确答案")
    analysis: str = Field(..., description="答案解析")

class QuestionBaseOnTextbookResponseBody(BaseModel):
    id: Optional[str] = Field('', description="请求id") 
    questions: List[Question] = Field(..., description="选择题列表")


class QuestionBaseOnImagesRequestBody(BaseModel):
    id: Optional[str] = Field('', description="请求id") 
    files: List[UploadFile] = File(..., description="图像文件")

class QuestionBaseOnImagesResponseBody(BaseModel):
    id: Optional[str] = Field('', description="请求id") 
    question: str = Field(..., description="选择题内容")
    answer: str = Field(..., description="正确答案")
    analysis: str = Field(..., description="答案解析")

class Option(BaseModel):
    A: str
    B: str
    C: str
    D: str

class ChoiceQuestionInfo(BaseModel):
    question: str
    options: Option
    answer: str
    analysis: str
choice_json_schema = ChoiceQuestionInfo.schema()

class QuestionInfo(BaseModel):
    question: str
    answer: str
    analysis: str
json_schema = QuestionInfo.schema()


class AutoAnnotateRequestBody(BaseModel):
    id: Optional[str] = Field('', description="请求id") 
    question: str = Field(..., description="题目内容")
    studentAnswer: str = Field(..., description="学生答案")
    standardAnswer: str = Field(..., description="参考答案")
    fullMark: str = Field(..., description="满分")

class AutoAnnotateResponseBody(BaseModel):
    id: Optional[str] = Field('', description="请求id") 
    score: str = Field(..., description="评分")
    basis: str = Field(..., description="评分依据")