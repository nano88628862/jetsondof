import base64, requests
URL = 'http://192.168.0.63:11434/api/chat' # 노트북의 Ollama
MODEL = 'gemma4' # 비전을 지원하는 모델이면 된다


def ask(image_path, question, system=None, schema=None):
    with open(image_path, 'rb') as f:
        img = base64.b64encode(f.read()).decode()
    msgs = []
    if system:
        msgs.append({'role': 'system', 'content': system})
    msgs.append({'role': 'user', 'content': question,
                 'images': [img]})
    body = {'model': MODEL, 'messages': msgs, 'stream': False,
            'options': {'temperature': 0}}
    if schema:
        body['format'] = schema # JSON 스키마로 출력을 묶는다
    r = requests.post(URL, json=body, timeout=300)  # 노트북 CPU 로 돌면 한 번에 1~4 분 걸림
    r.raise_for_status()
    return r.json()['message']['content']


if __name__ == '__main__':
    print(ask('scene.jpg', '테이블 위 물체가 어디에 있는지 설명해 줘'))
