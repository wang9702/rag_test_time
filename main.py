import uvicorn
import utils
from fastapi import FastAPI, applications, HTTPException, UploadFile, File, Body
from typing import List
from loguru import logger
from config import config
from application_deepthink import deepthink_model_generate_answer, deepthink_rag_generate_answer
from application import error_rate_analysis_llm, pbl_score_llm, model_generate_answer, rag_generate_answer
from llama_index.core.llms import ChatMessage
from fastapi.responses import StreamingResponse

applications.get_swagger_ui_html = utils.swagger_monkey_patch
logger.add(config.log_path, rotation='00:00', enqueue=True, encoding='utf8')

app = FastAPI()
education_assistant_rabbitmq_sender = utils.RabbitMQSender(config.education_assistant_rabbitmq_config)
experiment_assistant_rabbitmq_sender = utils.RabbitMQSender(config.experiment_assistant_rabbitmq_config)


@app.post('/zyzxy/assistant', tags=['智医通'], summary="AI助手")
def zyt_assistant(request: utils.AssistantRequestBody):
    logger.info(f'请求内容：{request}')
    id = request.id if request.id else ''
    question = request.question.strip('\n') if request.question else ''
    messages = request.history
    project = request.project
    application = request.application
    stream_output = request.streamOutput
    # enable_rag = request.enableRag
    # enable_think = request.enableThink
    answer_mode = request.answerMode
    file_list = request.fileList
    enable_think = request.enableThink

    if application not in list(config.education_assistant_rabbitmq_config['queue'].keys()):
        raise HTTPException(status_code=400, detail="无效的application参数值")

    if project == 'zyt':
        rabbitmq_sender = education_assistant_rabbitmq_sender
    else:
        rabbitmq_sender = experiment_assistant_rabbitmq_sender

    result = {'id': id, 'answer': '', 'completed': 0, 'references': []}
    try:
        # if file_list:
        #     chat_with_file(question, file_list, messages, enable_think, application, stream_output, result, rabbitmq_sender)
        # else:
        if answer_mode == '教材内容搜索':
            enable_think = False
            enable_rag = True
        elif answer_mode == '双通路':
            enable_think = True
            enable_rag = True
        else:
            enable_think = True
            enable_rag = False

        if enable_think:
            if not enable_rag:
                # result = deepthink_model_generate_answer(question, messages, application, stream_output, result, rabbitmq_sender)
                return StreamingResponse(deepthink_model_generate_answer(question, messages, application, stream_output, result, rabbitmq_sender), media_type='text/plain; charset=utf-8')
            else:
                # result = deepthink_rag_generate_answer(question, messages, application, stream_output, result, rabbitmq_sender, project)
                return StreamingResponse(deepthink_rag_generate_answer(question, messages, application, stream_output, result, rabbitmq_sender, project), media_type='text/plain; charset=utf-8')
        else:
            if not enable_rag:
                # result = model_generate_answer(question, messages, application, stream_output, result, rabbitmq_sender)
                return StreamingResponse(model_generate_answer(question, messages, application, stream_output, result, rabbitmq_sender), media_type='text/plain; charset=utf-8')
            else:
                # result = rag_generate_answer(question, messages, application, stream_output, result, rabbitmq_sender, project)
                return StreamingResponse(rag_generate_answer(question, messages, application, stream_output, result, rabbitmq_sender, project), media_type='text/plain; charset=utf-8')
        # logger.info(f'输出: {result}')
        # return StreamingResponse(generate(text), media_type='text/plain; charset=utf-8')
    except Exception as e:
        logger.error(f'回答失败: {str(e)}')


if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=config.port)