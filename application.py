import re
from config import config
from llama_index.core import Settings
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import load_index_from_storage
from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.core import StorageContext, PromptTemplate
from llama_index.storage.docstore.mongodb import MongoDocumentStore
from llama_index.storage.index_store.mongodb import MongoIndexStore
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from loguru import logger
from llama_index.core.llms import ChatMessage
import json
import requests
from llama_index.core.query_engine import CitationQueryEngine

llm = OpenAILike(
    model=config.model_id_7B,
    api_key=config.openai_api_key_7B,
    api_base=config.openai_api_base_7B,
    is_chat_model=True,
    temperature=config.assistant_temperature
)

error_rate_analysis_llm = OpenAILike(
    model=config.model_id_7B,
    api_key=config.openai_api_key_7B,
    api_base=config.openai_api_base_7B,
    is_chat_model=True,
    temperature=config.error_rate_analysis_temperature
)

pbl_score_llm = OpenAILike(
    model=config.model_id_7B,
    api_key=config.openai_api_key_7B,
    api_base=config.openai_api_base_7B,
    is_chat_model=True,
    temperature=config.pbl_score_temperature
)

vector_store = MilvusVectorStore(
    uri=config.milvus_uri, 
    token=config.milvus_token,
    collection_name=config.milvus_collection_name,
    # text_key="paragraph",
    dim=1024, 
)

Settings.llm = llm
Settings.embed_model = HuggingFaceEmbedding(
    model_name = config.embedding_model_path, device=config.device
)

storage_context = StorageContext.from_defaults(
    docstore=MongoDocumentStore.from_uri(config.mongo_uri,db_name=config.mongo_db_name),
    index_store=MongoIndexStore.from_uri(config.mongo_uri,db_name=config.mongo_db_name),
    vector_store=vector_store
)
index = load_index_from_storage(storage_context=storage_context)
# retriever = index.as_retriever(similarity_top_k=5)
# chat_engine = index.as_chat_engine(chat_mode="condense_question", similarity_top_k=10, node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.15)]) 
query_engine = index.as_query_engine(streaming=True, similarity_top_k=config.similarity_top_k, node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.15)])
custom_qa_prompt = PromptTemplate("""\
下面是上下文信息:
---------------------
{context_str}
---------------------
根据上下文信息简洁和专业的回答用户的问题，回答中不要出现根据提供的信息等字眼，直接回答问题。如果无法从中得到答案，只需要回答“抱歉，不能回答您的问题。启真目前还没有学到这些知识呢，正在努力学习中。”，不要回答其它内容。
问题: {query_str}
回答: 
"""
)
query_engine.update_prompts(
    {"response_synthesizer:text_qa_template": custom_qa_prompt}
)

citation_query_engine = CitationQueryEngine.from_args(
    index,
    similarity_top_k=config.similarity_top_k,
    citation_chunk_size=1024,
    streaming=True,
    node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.15)]
)
custom_catation_qa_prompt = PromptTemplate("""\
请参考下面的上下文信息简洁专业的回答问题，并严格遵循：                         
1. 回答中不要出现根据提供的信息等字眼                                 
2. 每个关键陈述后面标注来源段落编号，格式如[1]
3. 若上下文中无相关信息，回答"抱歉，不能回答您的问题。启真目前还没有学到这些知识呢，正在努力学习中。"
上下文：
{context_str}
问题：{query_str}
回答：
"""
)
citation_query_engine.update_prompts(
    {"response_synthesizer:text_qa_template": custom_catation_qa_prompt}
)


def get_references(nodes):
    references = []
    for node in nodes:
        tmp_dict = {}
        node_dict = node.dict()['node']
        tmp_dict['metadata'] = node_dict['metadata']
        tmp_dict['content'] = node_dict['text'].replace('\\n', '\n').replace('http://qjkj.zjclwj.cn:9100/', 'https://openapi.blessingwhale.com:7777/yxyjxzntfw/minio/')
        tmp_dict['content'] = re.sub(r'\n+', '\n', tmp_dict['content'])
        references.append(tmp_dict)
    logger.info(references)
    return references


def model_generate_answer(question, messages, application, stream_output, result, rabbitmq_sender):
    prompt = question
    if len(messages) > 0:
        questions = [message.content for message in messages[-config.dialogue_rounds*2::2]]
        prompt = '\n'.join(questions) + '\n' + f'上面的几个历史问题已经回答过了，不需要再回答，只需要结合上面的几个问题回答下面的问题：\n{question}' 
    messages = [
        {'role': 'system', 'content': '你是由浙江大学医学院和浙江大学计算机创新技术研究院联合研发的启真医学大语言模型。'},
        {'role': 'user', 'content': prompt}
    ]
    messages = [ChatMessage(**msg) for msg in messages]
    chat_response = llm.stream_chat(messages=messages)
    tmp_answer = ''
    for char in chat_response:
        if char.delta == '':
            continue
        tmp_answer += char.delta
        yield char.delta.encode('utf-8')
    logger.info(f'返回内容：{tmp_answer}')
    #     result['answer'] = tmp_answer
    #     if stream_output:
    #         rabbitmq_sender.send_message(result, application)
    # result['completed'] = 1
    # rabbitmq_sender.send_message(result, application)
    # return result

def rag_generate_answer(question, messages, application, stream_output, result, rabbitmq_sender, project):
    payload = json.dumps({'id': '', 'query': question})
    query_route_response = requests.post(config.query_route_service_url, data=payload)
    query_route_response = json.loads(query_route_response.text)

    if query_route_response.get('queryType') == 'cognition':
        return model_generate_answer(question, messages, application, stream_output, result, rabbitmq_sender)
    else:
        if len(messages) > 0:
            history_questions = [message.content for message in messages[-config.dialogue_rounds*2::2]]
            custom_rewrite_prompt = f'用户问过的历史问题如下：\n{history_questions}\n当前提出的问题如下：\n{question}\n\n请结合用户问过的历史问题，对当前提出的问题进行重写，在不改变用户意图的情况下尽可能简洁。\n'
            messages = [ChatMessage(**{'role': 'user', 'content': custom_rewrite_prompt})]
            response = error_rate_analysis_llm.chat(messages)
            rewrite_question = str(response.message.content)
            logger.info(f'重写后的问题为：{rewrite_question}')
        else:
            rewrite_question = question
        if project == 'experiment':
            res = query_engine.query(rewrite_question)
        else:
            res = citation_query_engine.query(rewrite_question)
        references = get_references(res.source_nodes)
        if references == []:
            logger.info('未召回到相关教材内容')
            return model_generate_answer(rewrite_question, messages, application, stream_output, result, rabbitmq_sender)
        else:
            result['references'] = get_references(res.source_nodes)
            tmp_answer = ''
            for char in res.response_gen:
                if char == '':
                    continue
                tmp_answer += char
                logger.info(tmp_answer)
                yield char.encode('utf-8')
            logger.info(f'返回内容：{tmp_answer}')
            #     tmp_answer = re.sub(r'\n+', '\n', tmp_answer)
            #     # tmp_answer = re.sub('<br/>', '', tmp_answer)
            #     tmp_answer = re.sub('\$\s*\{', '${', tmp_answer)
            #     tmp_answer = re.sub('\}\s*\$', '}$', tmp_answer)
            #     tmp_answer = tmp_answer.replace('Source', '来源')
            #     result['answer'] = tmp_answer
            #     if stream_output:
            #         rabbitmq_sender.send_message(result, application)
            # result['completed'] = 1
            # rabbitmq_sender.send_message(result, application)
            # return result