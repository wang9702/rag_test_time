import httpx
import asyncio
import time
import json


questions = [
    '高尿酸血症怎么治疗',
    '高血压吃什么药',
    '精神障碍的病因与发病机制是什么',
    '细胞的基本功能有哪些',
    '感染性疾病为什么会导致DIC'
]

async def chat_one(concurrency, i, url, payload):
    
    start_time = time.time()
    first_time = 0
    tokens = 0
    # 使用异步客户端
    async with httpx.AsyncClient(timeout=None) as client:
        # 发起 POST 请求，并启用流式响应
        async with client.stream("POST", url, json=payload) as response:
            if response.status_code != 200:
                print(f"请求失败: {response.status_code} {await response.aread()}")
                return

            # 流式读取响应数据
            tmp_answer = ''
            async for chunk in response.aiter_bytes():
                if chunk:
                    try:
                        if not first_time:
                            first_time = time.time() - start_time
                        text = chunk.decode("utf-8")
                        tmp_answer += text
                        tokens += 1
                        # print(tmp_answer)
                    except UnicodeDecodeError:
                        # 容错：替换无法解码的字符
                        text = chunk.decode("utf-8", errors="replace")
                        print(f"流式接收: {text}", end="")
    end_time = time.time()
    total_time = end_time - start_time
    throughput = tokens / total_time
    percentage = (i / (concurrency * len(questions))) * 100
    print(f"进度: {percentage:.1f}%")
    return {
        "并发量(concurrency)": concurrency,
        # "模型名字(model_name)": '',
        "首token延迟(first_token_latency)": first_time,
        "响应延迟(inference_latency)": total_time,
        "吞吐量(throughput)": throughput,
        "令牌数(token)": tokens,
        "字符数(len)": len(tmp_answer),
        "prompt": payload['question'],
        "response": tmp_answer,
        "start_time": start_time,
    }

        
async def worker(semaphore, concurrency, i, url, payload):
    async with semaphore:
        result = await chat_one(concurrency, i, url, payload)
        return result


async def main(concurrency, url):
    semaphore = asyncio.Semaphore(concurrency)
    tasks = []
    for i in range(concurrency*len(questions)):
        payload = {
            'id': str(i),
            'question': questions[i % len(questions)],
            'project': 'experiment',
            'application': 'test',
            'streamOutput': True,
            'answerMode': '双通路'
        }
        tasks.append(worker(semaphore, concurrency, i, url, payload))
    results = await asyncio.gather(*tasks)
    json.dump(results, open(f"result_{concurrency}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return results

# 运行
if __name__ == "__main__":
    url = "http://192.168.7.151:8915/zyzxy/assistant"
    concurrency = 4
    res = asyncio.run(main(concurrency, url))
    print(res)