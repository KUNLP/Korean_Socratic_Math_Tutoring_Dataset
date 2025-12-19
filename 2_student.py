# 튜터 발화에 대한 학생 응답 생성
import json
import time
from pathlib import Path
from tqdm import tqdm

from vllm import LLM, SamplingParams

# ------------------- 설정 -------------------
# 사용할 모델 이름
MODEL_NAME = "skt/A.X-4.0-Light"
# 입력 데이터 파일 경로
IN_PATH    = "data/data9.json"
# 결과 저장 파일 경로
OUT_PATH   = "data/results9_vllm.json"

# vLLM 엔진 설정 (GPU 메모리에 맞춰 조정)
VLLM_KW = dict(
    model=MODEL_NAME,
    dtype="bfloat16",
    trust_remote_code=True,
    max_model_len=8192,
    gpu_memory_utilization=0.9,
    swap_space=0
)

# 생성(Sampling) 관련 설정
SAMPLING = SamplingParams(
    max_tokens=512,      # 최대 생성 토큰 수
    temperature=0.7,
    top_p=0.9,
    n=1,                 # 프롬프트당 1개의 답변만 생성
    repetition_penalty=1.05,
    seed=42
)

# 한 번에 vLLM 스케줄러에 보낼 프롬프트 개수
CHUNK_SIZE = 1024
# --------------------------------------------

def create_student_prompt(item: dict) -> str:
    """
    JSON 데이터 항목(item)을 입력받아
    학생 모델에게 전달할 최종 프롬프트 문자열을 생성합니다.
    """
    problem = item["problem"]
    
    # 대화 기록을 "역할: 발화" 형식으로 변환
    conversation_history = []
    role_map = {"student": "학생", "tutor": "튜터"}
    for message in item["conversation"]:
        role = role_map.get(message["role"], "알 수 없음")
        utterance = message["utterance"]
        conversation_history.append(f"{role}: {utterance}")
        
    conv_text = "\n".join(conversation_history)
    tutor_msg = item["conversation"][-1]["utterance"]

    # 기존 코드와 동일한 프롬프트 템플릿 사용
    prompt = f"""
    당신은 수학 튜터링에 참가하여 수학 문제 풀이를 연습하는 초등학생입니다.
    튜터의 질문에만 반응하세요.

    응답 규칙(엄수):
    1) 튜터의 질문을 대해, 풀이 과정이나 이해한 내용을 설명하세요.
    2) 학생의 첫 발화 내용에는 오류가 포함된 풀이입니다. 따라서 이전에 지적된 방법/수식을 그대로 반복하지 마세요. 
    3) 대화 기록의 "마지막 튜터 발화"를 근거로 삼아 지난 오류나 지적 사항을 다시 확인하고, 그 수정 사항을 적용해 답하세요.
    4) 단위/조건을 재확인하고, 불필요한 설명은 금지합니다.
    5) 답변은 25단어 이내로 작성하세요.

문제: {problem}
대화 기록:
{conv_text}
튜터: {tutor_msg}

학생: [여기에 답변을 작성하세요]
    """
    return prompt

def main():
    # 1. 데이터 로드
    try:
        with open(IN_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"📄 총 {len(data)}개의 데이터를 '{IN_PATH}' 파일에서 불러왔습니다.")
    except FileNotFoundError:
        print(f"오류: '{IN_PATH}' 파일을 찾을 수 없습니다.")
        return

    # 2. vLLM 엔진 초기화
    print("🚀 vLLM 엔진을 초기화합니다...")
    llm = LLM(**VLLM_KW)
    print("✅ 엔진 초기화 완료.")

    t0 = time.time()

    # 3. 청크(Chunk) 단위로 모든 데이터에 대한 추론 실행
    # (데이터가 매우 많을 경우를 대비해 청크 단위로 나누어 처리)
    for s in tqdm(range(0, len(data), CHUNK_SIZE), desc="Batches"):
        e = min(s + CHUNK_SIZE, len(data))
        batch_data = data[s:e]

        # 현재 배치에 대한 모든 프롬프트를 미리 생성
        prompts = [create_student_prompt(item) for item in batch_data]

        # vLLM을 통해 프롬프트 리스트를 한 번에 처리
        outputs = llm.generate(prompts, SAMPLING)

        # 생성된 결과를 원래 데이터에 추가
        for i, out in enumerate(outputs):
            item = batch_data[i]
            generated_text = out.outputs[0].text.strip()
            
            # 화면에 결과 출력
            print(f"\n--- [데이터 #{s+i+1}] ---")
            print(f"[튜터 질문]: {item['conversation'][-1]['utterance']}")
            print(f"[✨ 생성된 학생 답변]: {generated_text}")
            
            # 원본 데이터에 생성된 답변 추가
            new_utterance = {
                "role": "student",
                "utterance": generated_text
            }
            item["conversation"].append(new_utterance)

    dur = time.time() - t0
    print(f"\n🎉 모든 데이터 처리 완료: {len(data)}개 / 소요 시간 {dur:.1f}초")

    # 4. 결과 저장
    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"💾 결과가 '{OUT_PATH}' 파일에 성공적으로 저장되었습니다.")

if __name__ == "__main__":
    main()