import streamlit as st

# Cấu hình page - PHẢI ĐẶT TRƯỚC TIÊN
st.set_page_config(
    page_title="Hệ thống sinh đề thi và chấm điểm tự động theo năng lực",
    page_icon="📝",
    layout="wide"
)

import pandas as pd
import numpy as np
import random
from scipy.optimize import minimize_scalar
import os
from pydantic import BaseModel, Field
from typing import List

# Import Google GenAI SDK
try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

# Thiết lập Gemini API
os.environ['GEMINI_API_KEY'] = 'AIzaSyDV3Zcr1CApwbyTdYEDmDXg9czlzfBS190'
# os.environ['GEMINI_API_KEY'] = ''

client = None
gemini_init_status = "Not initialized"

if GENAI_AVAILABLE:
    try:
        if 'GEMINI_API_KEY' not in os.environ or not os.environ['GEMINI_API_KEY']:
            gemini_init_status = "❌ GEMINI_API_KEY not set"
            print("LỖI: Vui lòng thiết lập GEMINI_API_KEY trước khi chạy.")
            GENAI_AVAILABLE = False
            client = None
        else:
            client = genai.Client()
            GEMINI_MODEL = 'gemini-2.0-flash-exp'
            gemini_init_status = "✅ Connected successfully"
            print(f"✅ Connected to Gemini API")
            print(f"✅ Model: {GEMINI_MODEL}")
            print(f"✅ Client object: {client}")
    except Exception as e:
        gemini_init_status = f"❌ Failed: {e}"
        print(f"❌ Gemini initialization failed: {e}")
        GENAI_AVAILABLE = False
        client = None
else:
    gemini_init_status = "❌ Google GenAI module not available"
    print("❌ Google GenAI module import failed")

# Tắt cảnh báo NumPy
np.seterr(all='ignore')

# ============ ĐỊNH NGHĨA CÁC HÀM IRT ============

def probability_correct_3pl(theta, a, b, c):
    """Tính xác suất P(Đúng|theta) theo mô hình 3 tham số (3PL)."""
    z = a * (theta - b)
    if z > 35: z = 35
    if z < -35: z = -35
    P = c + (1 - c) / (1 + np.exp(-z))
    return P

def item_information(theta, a, b, c):
    """Tính Hàm Thông tin I(theta)."""
    P = probability_correct_3pl(theta, a, b, c)
    Q = 1 - P
    P = max(min(P, 1 - 1e-9), 1e-9)
    if c >= 1: return 0
    I = a**2 * (Q / P) * ((P - c) / (1 - c))**2
    return I

# ============ SCHEMA CHO GEMINI ============

class GeneratedQuestion(BaseModel):
    subject: str = Field(description="The academic subject, e.g., 'Database Systems'.")
    topic: str = Field(description="The specific knowledge topic, e.g., 'Normalization'.")
    question: str = Field(description="The text of the multiple-choice question.")
    option_a: str = Field(description="The content for option A.")
    option_b: str = Field(description="The content for option B.")
    option_c: str = Field(description="The content for option C.")
    option_d: str = Field(description="The content for option D.")
    correct_option: str = Field(description="The letter of the correct option (A, B, C, or D).")

# ============ HÀM SINH CÂU HỎI VỚI GEMINI ============

def generate_question_with_gemini(target_subject, target_topic, current_theta):
    """Sinh câu hỏi mới sử dụng Gemini API."""
    if not GENAI_AVAILABLE or client is None:
        print("❌ [Gemini] Client not available")
        return None
    
    prompt = f"""
    You are an expert in psychometrics and {target_subject}.
    Your task is to create a single multiple-choice question on the topic '{target_topic}'.
    The question must have a perceived difficulty level (IRT 'b' parameter) that is CLOSE TO {current_theta:.2f}.
    Generate the question, four distinct options (A, B, C, D), and specify the correct option letter.
    """
    
    try:
        print("🔄 [Gemini] Calling API...")
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GeneratedQuestion,
            )
        )
        
        generated_data = response.parsed
        print(f"✅ [Gemini] Generated question: {generated_data.question[:50]}...")
        
        result = {
            'subject': generated_data.subject,
            'topic': generated_data.topic,
            'question': generated_data.question,
            'option_a': generated_data.option_a,
            'option_b': generated_data.option_b,
            'option_c': generated_data.option_c,
            'option_d': generated_data.option_d,
            'correct_option': generated_data.correct_option.strip().upper()
        }
        return result
    except Exception as e:
        print(f"❌ [Gemini] Error: {e}")
        st.error(f"Lỗi khi gọi Gemini API: {e}")
        return None

# ============ LỚP HỆ THỐNG CAT ============

class AdaptiveTestingSystem:
    def __init__(self, item_bank_df):
        self.item_bank = item_bank_df
        self.administered_items_id = []
        self.responses = []
        self.theta_estimate = 0.0
        self.theta_se = 1.0
        self.next_llm_id = self.item_bank.index.max() + 1
        self.topics = self.item_bank['topic'].unique().tolist()
        self.subjects = self.item_bank['subject'].unique().tolist()
        self.topic_performance = {topic: {'correct': 0, 'total': 0} for topic in self.topics}

    def _log_likelihood(self, theta):
        LL = 0.0
        try:
            answered_df = self.item_bank.loc[self.administered_items_id]
        except KeyError:
            return 100000.0

        for index, row in answered_df.iterrows():
            try:
                r_index = self.administered_items_id.index(index)
                r = self.responses[r_index]
            except ValueError:
                continue

            a, b, c = row['a_discrimination'], row['b_difficulty'], row['c_guessing']
            P = probability_correct_3pl(theta, a, b, c)
            P = max(min(P, 1 - 1e-9), 1e-9)

            if r == 1:
                LL += np.log(P)
            else:
                LL += np.log(1 - P)

        return -LL

    def estimate_theta(self):
        if not self.responses:
            return self.theta_estimate, self.theta_se

        # Sử dụng theta hiện tại làm điểm khởi đầu tốt hơn
        # Ước lượng đơn giản: nếu trả lời đúng nhiều hơn → theta dương
        correct_count = sum(self.responses)
        total_count = len(self.responses)
        
        if correct_count == 0:
            # Tất cả đều sai → theta âm
            initial_guess = -2.0
        elif correct_count == total_count:
            # Tất cả đều đúng → theta dương
            initial_guess = 2.0
        else:
            # Ước lượng sơ bộ dựa trên tỷ lệ đúng
            initial_guess = self.theta_estimate if abs(self.theta_estimate) < 3 else 0.0
        
        # Tối ưu hóa với bounds rộng hơn và bracket tốt hơn
        result = minimize_scalar(
            self._log_likelihood, 
            bounds=(-4, 4), 
            method='bounded',
            options={'xatol': 0.01}
        )
        
        self.theta_estimate = result.x
        
        # Debug info
        print(f"[MLE] Correct: {correct_count}/{total_count}, Theta: {self.theta_estimate:.3f}")

        total_information = 0
        answered_df = self.item_bank.loc[self.administered_items_id]

        for index, row in answered_df.iterrows():
            a, b, c = row['a_discrimination'], row['b_difficulty'], row['c_guessing']
            total_information += item_information(self.theta_estimate, a, b, c)

        if total_information > 0:
            self.theta_se = 1 / np.sqrt(total_information)
        else:
            self.theta_se = 1.0

        return self.theta_estimate, self.theta_se

    def _fallback_item(self, current_theta):
        """Tìm câu hỏi chưa được hỏi có độ khó gần theta nhất."""
        available_items = self.item_bank[~self.item_bank.index.isin(self.administered_items_id)].copy()

        if available_items.empty:
            return None

        available_items['distance'] = np.abs(available_items['b_difficulty'] - current_theta)
        best_item_id = available_items['distance'].idxmin()
        fallback_item = available_items.loc[best_item_id].copy()
        if 'source' not in fallback_item or pd.isna(fallback_item['source']):
            fallback_item['source'] = '📚 Question Bank Excel (200 câu)'
        return fallback_item

    # def select_next_item(self, use_llm=False):
    #     """Chọn câu hỏi tối ưu bằng CAT (Maximum Information)."""
    #     current_theta, current_se = self.estimate_theta()
    #     available_items = self.item_bank[~self.item_bank.index.isin(self.administered_items_id)].copy()

    #     if not available_items.empty:
    #         information_values = available_items.apply(
    #             lambda row: item_information(current_theta, row['a_discrimination'], row['b_difficulty'], row['c_guessing']),
    #             axis=1
    #         )

    #         best_item_id = information_values.idxmax()
    #         next_item = available_items.loc[best_item_id].copy()
    #         if 'source' not in next_item or pd.isna(next_item['source']):
    #             next_item['source'] = '📚 Question Bank (200 câu)'
    #         max_info = information_values.max()
            
    #         # Nếu bật LLM và thông tin thấp, sinh câu mới
    #         if use_llm and GENAI_AVAILABLE and max_info < 0.3 and len(self.administered_items_id) >= 1:
    #             generated_item = self._generate_item_with_llm(current_theta)
    #             if generated_item is not None:
    #                 return generated_item
            
    #         return next_item

    #     # Nếu hết câu hỏi và có LLM, sinh câu mới
    #     if use_llm and GENAI_AVAILABLE:
    #         generated_item = self._generate_item_with_llm(current_theta)
    #         if generated_item is not None:
    #             return generated_item
        
    #     return None
    
    def select_next_item(self, use_llm=False):
        "Chọn câu hỏi tối ưu bằng CAT (Maximum Information). Đồng thời dùng AI sinh câu với xác suất 50%."

        current_theta, current_se = self.estimate_theta()
        
        # Các câu chưa dùng
        available_items = self.item_bank[~self.item_bank.index.isin(self.administered_items_id)].copy()

        # Nếu còn câu hỏi trong ngân hàng
        if not available_items.empty:
            
            # -----------------------------------------------
            # ÁP DỤNG LUẬT 2: ĐIỀU CHỈNH TẦN SUẤT CHỦ ĐỀ
            # (Ưu tiên các chủ đề có hiệu suất thấp)
            # -----------------------------------------------
            
            target_topic_boost = None
            # Giả định self.topic_performance đã được định nghĩa và cập nhật (Luật 2)
            # Tìm chủ đề cần tăng cường (dưới 50% đúng và đã có ít nhất 2 câu hỏi)
            for topic, perf in self.topic_performance.items():
                if perf['total'] >= 2 and perf['correct'] / perf['total'] < 0.5:
                    target_topic_boost = topic
                    break
            
            if target_topic_boost:
                # Ưu tiên tìm câu hỏi trong chủ đề cần tăng cường
                priority_items = available_items[available_items['topic'] == target_topic_boost].copy()
                if not priority_items.empty:
                    # Nếu có câu hỏi thuộc chủ đề đó, chỉ xét các câu này
                    available_items = priority_items
                    print(f"[Luật 2] Ưu tiên Chủ đề: {target_topic_boost} (Hiệu suất thấp)")
                else:
                    print(f"[Luật 2] Chủ đề {target_topic_boost} đã hết câu hỏi. Tiếp tục tìm kiếm chung.")
            
            # -----------------------------------------------
            # CHỌN CÂU HỎI TỐI ƯU (MAXIMUM INFORMATION)
            # -----------------------------------------------
            
            information_values = available_items.apply(
                lambda row: item_information(
                    current_theta,
                    row['a_discrimination'],
                    row['b_difficulty'],
                    row['c_guessing']
                ),
                axis=1
            )

            best_item_id = information_values.idxmax()
            next_item = available_items.loc[best_item_id].copy()
            if 'source' not in next_item or pd.isna(next_item['source']):
                next_item['source'] = '📚 Question Bank (200 câu) + Luật 2'

            max_info = information_values.max()

            # Xác suất dùng AI: 30%
            AI_PROB = 0.3
            use_ai = False

            if use_llm and GENAI_AVAILABLE:
                # 1) max_info thấp → ưu tiên AI
                if max_info < 0.5:
                    use_ai = True
                # 2) hoặc random (30%)
                elif random.random() < AI_PROB:
                    use_ai = True

            # Nếu quyết định dùng AI, sinh câu hỏi mới
            # Điều kiện tối thiểu: đã trả lời ít nhất 1 câu
            if use_ai and len(self.administered_items_id) >= 1: 
                generated_item = self._generate_item_with_llm(current_theta)
                if generated_item is not None:
                    # Nếu LLM sinh câu, câu này sẽ thuộc chủ đề ngẫu nhiên
                    return generated_item

            # Nếu không dùng AI → trả câu tốt nhất từ bank
            return next_item

        # Nếu hết câu hỏi trong bank → sinh câu từ AI
        if use_llm and GENAI_AVAILABLE:
            return self._generate_item_with_llm(current_theta)

        return None

    
    def _generate_item_with_llm(self, current_theta):
        """Sinh câu hỏi mới với Gemini."""
        print(f"\n🤖 [LLM] Attempting to generate question for theta={current_theta:.2f}")
        
        if not GENAI_AVAILABLE or client is None:
            print("❌ [LLM] Gemini not available, using fallback")
            return self._fallback_item(current_theta)
        
        target_topic = random.choice(self.topics)
        target_subject = self.item_bank[self.item_bank['topic'] == target_topic]['subject'].iloc[0]
        
        print(f"🎯 [LLM] Generating for: {target_subject} - {target_topic}")
        generated_data = generate_question_with_gemini(target_subject, target_topic, current_theta)
        
        if generated_data is None:
            return self._fallback_item(current_theta)
        
        new_b = current_theta + np.random.uniform(-0.1, 0.1)
        
        new_item = pd.Series({
            'ID_CauHoi': self.next_llm_id,
            'subject': target_subject,
            'topic': target_topic,
            'question': generated_data.get('question', 'Câu hỏi mẫu'),
            'option_a': generated_data.get('option_a', 'Đáp án A'),
            'option_b': generated_data.get('option_b', 'Đáp án B'),
            'option_c': generated_data.get('option_c', 'Đáp án C'),
            'option_d': generated_data.get('option_d', 'Đáp án D'),
            'correct_option': generated_data.get('correct_option', 'A').strip().upper(),
            'a_discrimination': 1.2,
            'b_difficulty': new_b,
            'c_guessing': 0.2,
            'difficulty_label': 'GENERATED_LLM',
            'source': f'🤖 LLM Generated ({GEMINI_MODEL})'
        })
        
        new_item_df = new_item.to_frame().T
        new_item_df.set_index('ID_CauHoi', inplace=True)
        self.item_bank = pd.concat([self.item_bank, new_item_df])
        self.next_llm_id += 1
        
        return new_item_df.iloc[0]

    def submit_answer(self, item_id, is_correct):
        """Ghi nhận câu trả lời và cập nhật năng lực."""
        self.administered_items_id.append(item_id)
        self.responses.append(is_correct)
        item = self.item_bank.loc[item_id]
        topic = item['topic']
        
        self.topic_performance[topic]['total'] += 1
        if is_correct == 1:
            self.topic_performance[topic]['correct'] += 1
        
        print(f"✅ [Luật 2] Cập nhật Chủ đề {topic}: Đúng={self.topic_performance[topic]['correct']}/{self.topic_performance[topic]['total']}")
        return self.estimate_theta()

# ============ TẢI DỮ LIỆU ============

@st.cache_data
def load_item_bank():
    """Tải Item Bank từ CSV."""
    try:
        df = pd.read_csv("dataset/dataset_200_questions.csv")
        df = df.rename(columns={
            'a': 'a_discrimination',
            'b': 'b_difficulty',
            'c': 'c_guessing',
            'id': 'ID_CauHoi'
        })
        
        required_cols = [
            'ID_CauHoi', 'subject', 'topic', 'question', 'option_a', 'option_b',
            'option_c', 'option_d', 'correct_option',
            'a_discrimination', 'b_difficulty', 'c_guessing', 'difficulty_label'
        ]
        
        for param in ['a_discrimination', 'b_difficulty', 'c_guessing']:
            df[param] = df[param].astype(float)
        
        df = df[required_cols].copy()
        df = df.set_index('ID_CauHoi')
        return df
    except FileNotFoundError:
        st.error("❌ Không tìm thấy file 'dataset/dataset_200_questions.csv'")
        return None

# ============ KHỞI TẠO SESSION STATE ============

if 'initialized' not in st.session_state:
    st.session_state.initialized = True
    st.session_state.item_bank = load_item_bank()
    st.session_state.item_bank_original = load_item_bank()  # Lưu bản gốc để thống kê
    st.session_state.test_system = None
    st.session_state.current_item = None
    st.session_state.question_number = 0
    st.session_state.max_questions = 10
    st.session_state.test_started = False
    st.session_state.test_finished = False
    st.session_state.selected_answer = None
    st.session_state.answer_submitted = False
    st.session_state.history = []
    st.session_state.selected_subject = None  # Môn học được chọn

# ============ GIAO DIỆN CHÍNH ============

st.title("📝 Hệ thống sinh đề thi và chấm điểm tự động theo năng lực")
st.markdown("""
### *Computerized Adaptive Testing với IRT 3PL*

**Nhóm 12:**
- Hoàng Công Danh - 240101039
- Đỗ Minh Khôi - 240101051  
- Cao Quyết Chiến - 240101005
- Lê Ngọc Thành - 240101074
""")
st.divider()

# Kiểm tra Item Bank
if st.session_state.item_bank is None:
    st.stop()

# ============ MÀNG HÌNH BẮT ĐẦU ============

if not st.session_state.test_started:
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("### 🎯 Chào mừng đến với hệ thống kiểm tra thích ứng!")
        st.info("""
        **Hướng dẫn:**
        - Chọn môn học bạn muốn kiểm tra
        - Hệ thống sẽ chọn câu hỏi phù hợp với năng lực của bạn
        - Mỗi câu trả lời sẽ cập nhật ước lượng năng lực (θ)
        - Câu hỏi tiếp theo sẽ được điều chỉnh dựa trên kết quả
        - Bài kiểm tra kết thúc khi đạt độ chính xác yêu cầu
        """)
        
        # Chọn môn học
        subjects = st.session_state.item_bank['subject'].unique().tolist()
        subjects.insert(0, "Tất cả các môn")
        
        st.session_state.selected_subject = st.selectbox(
            "📚 Chọn môn học:",
            subjects,
            index=0
        )
        
        st.session_state.max_questions = st.slider(
            "Số câu hỏi tối đa:",
            min_value=5,
            max_value=20,
            value=10
        )
        
        st.markdown("---")
        
        if st.button("🚀 Bắt Đầu Kiểm Tra", type="primary", use_container_width=True):
            # Lọc item bank theo môn học nếu cần
            if st.session_state.selected_subject and st.session_state.selected_subject != "Tất cả các môn":
                filtered_bank = st.session_state.item_bank[
                    st.session_state.item_bank['subject'] == st.session_state.selected_subject
                ].copy()
                st.session_state.test_system = AdaptiveTestingSystem(filtered_bank)
            else:
                st.session_state.test_system = AdaptiveTestingSystem(st.session_state.item_bank.copy())
            
            st.session_state.current_item = st.session_state.test_system.select_next_item(use_llm=False)
            st.session_state.test_started = True
            st.session_state.question_number = 1
            st.rerun()

# ============ GIAO DIỆN KIỂM TRA ============

elif st.session_state.test_started and not st.session_state.test_finished:
    
    # Thanh tiến trình
    progress = st.session_state.question_number / st.session_state.max_questions
    st.progress(progress, text=f"Câu hỏi {st.session_state.question_number}/{st.session_state.max_questions}")
    
    # Thông tin năng lực hiện tại
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Năng lực ước lượng (θ)", f"{st.session_state.test_system.theta_estimate:.3f}")
    with col2:
        st.metric("Sai số chuẩn (SE)", f"{st.session_state.test_system.theta_se:.3f}")
    with col3:
        st.metric("Số câu đã trả lời", f"{len(st.session_state.test_system.responses)}")
    
    st.divider()
    
    # Hiển thị câu hỏi
    if st.session_state.current_item is not None:
        item = st.session_state.current_item
        
        st.markdown(f"### 📌 Câu hỏi số {st.session_state.question_number}")
        
        # Hiển thị nguồn câu hỏi
        source = item.get('source', '📚 Question Bank Excel (200 câu)')
        if '🤖' in source or 'LLM' in source:
            st.success(f"**Nguồn:** {source}")
        else:
            st.info(f"**Nguồn:** {source}")
        
        st.info(f"**Môn:** {item['subject']} | **Chủ đề:** {item['topic']} | **Độ khó:** {item['b_difficulty']:.2f}")
        
        st.markdown(f"#### {item['question']}")
        
        # Radio buttons cho các lựa chọn
        options = {
            'A': item['option_a'],
            'B': item['option_b'],
            'C': item['option_c'],
            'D': item['option_d']
        }

        # Thêm placeholder để không chọn mặc định
        all_options = ["", *options.keys()]

        def format_choice(x):
            if x == "":
                return "— Chưa chọn —"
            return f"{x}. {options[x]}"

        if not st.session_state.answer_submitted:
            st.session_state.selected_answer = st.radio(
                "Chọn đáp án của bạn:",
                all_options,
                index=0,  # đảm bảo placeholder được chọn mặc định
                format_func=format_choice,
                key=f"answer_{st.session_state.question_number}"
            )

            col1, col2, col3 = st.columns([1, 1, 2])
            with col1:
                if st.button("✅ Xác Nhận", type="primary", use_container_width=True):
                    # Không cho submit nếu chưa chọn A/B/C/D
                    if st.session_state.selected_answer == "":
                        st.warning("Vui lòng chọn một đáp án trước khi xác nhận!")
                    else:
                        correct_answer = item['correct_option'].strip().upper()
                        is_correct = st.session_state.selected_answer == correct_answer

                        # Cập nhật hệ thống
                        theta, se = st.session_state.test_system.submit_answer(item.name, 1 if is_correct else 0)

                        # Lưu lịch sử VÀO ĐÂY (chỉ chạy 1 lần)
                        st.session_state.history.append({
                            'question_num': st.session_state.question_number,
                            'subject': item['subject'],
                            'topic': item['topic'],
                            'difficulty': item['b_difficulty'],
                            'source': item.get('source', '📚 Question Bank Excel (200 câu)'),
                            'your_answer': st.session_state.selected_answer,
                            'correct_answer': correct_answer,
                            'is_correct': is_correct,
                            'theta': theta,
                            'se': se
                        })

                        st.session_state.answer_submitted = True
                        st.rerun()

        # Hiển thị kết quả sau khi submit
        else:
            # correct_answer = item['correct_option'].strip().upper()
            # is_correct = st.session_state.selected_answer == correct_answer
            # Lấy kết quả từ lịch sử (vì logic đã được chuyển lên trên)
            last_entry = st.session_state.history[-1]
            correct_answer = last_entry['correct_answer']
            is_correct = last_entry['is_correct']
            theta = last_entry['theta']
            se = last_entry['se']
            
            # Hiển thị kết quả
            if is_correct:
                st.success(f"✅ **ĐÚNG!** Đáp án chính xác là: **{correct_answer}**")
            else:
                st.error(f"❌ **SAI!** Đáp án đúng là: **{correct_answer}** (Bạn chọn: {st.session_state.selected_answer})")
            
            # Cập nhật hệ thống
            # theta, se = st.session_state.test_system.submit_answer(item.name, 1 if is_correct else 0)
            
            # Lưu lịch sử
            # st.session_state.history.append({
            #     'question_num': st.session_state.question_number,
            #     'subject': item['subject'],
            #     'topic': item['topic'],
            #     'difficulty': item['b_difficulty'],
            #     'source': item.get('source', '📚 Question Bank Excel (200 câu)'),
            #     'your_answer': st.session_state.selected_answer,
            #     'correct_answer': correct_answer,
            #     'is_correct': is_correct,
            #     'theta': theta,
            #     'se': se
            # })
            
            st.info(f"🔄 **Cập nhật năng lực:** θ = {theta:.3f} | SE = {se:.3f}")
            
            # Kiểm tra điều kiện dừng
            if se < 0.4 and st.session_state.question_number >= 5:
                st.session_state.test_finished = True
                st.balloons()
                st.success("🎉 **Hoàn thành!** Độ chính xác ước lượng đã đạt yêu cầu.")
                if st.button("📊 Xem Kết Quả", type="primary", use_container_width=True):
                    st.rerun()
            elif st.session_state.question_number >= st.session_state.max_questions:
                st.session_state.test_finished = True
                st.balloons()
                st.success("🎉 **Hoàn thành!** Đã đạt số câu hỏi tối đa.")
                if st.button("📊 Xem Kết Quả", type="primary", use_container_width=True):
                    st.rerun()
            else:
                if st.button("➡️ Câu Hỏi Tiếp Theo", type="primary", use_container_width=True):
                    # Sử dụng LLM nếu có Gemini key
                    use_llm_generation = GENAI_AVAILABLE
                    
                    # Hiển thị loading khi gọi LLM
                    if use_llm_generation:
                        with st.spinner('🤖 Đang sinh câu hỏi thích ứng từ AI...'):
                            st.session_state.current_item = st.session_state.test_system.select_next_item(use_llm=use_llm_generation)
                    else:
                        st.session_state.current_item = st.session_state.test_system.select_next_item(use_llm=False)
                    
                    st.session_state.question_number += 1
                    st.session_state.answer_submitted = False
                    st.session_state.selected_answer = None
                    st.rerun()

# ============ GIAO DIỆN KẾT QUẢ ============

elif st.session_state.test_finished:
    st.success("### 🎉 Bài Kiểm Tra Hoàn Thành!")
    
    # Kết quả cuối cùng
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🎯 Năng lực cuối cùng (θ)", f"{st.session_state.test_system.theta_estimate:.3f}")
    with col2:
        st.metric("📏 Sai số chuẩn (SE)", f"{st.session_state.test_system.theta_se:.3f}")
    with col3:
        correct_count = sum([h['is_correct'] for h in st.session_state.history])
        st.metric("✅ Số câu đúng", f"{correct_count}/{len(st.session_state.history)}")
    
    st.divider()
    
    # Biểu đồ phát triển năng lực
    st.markdown("### 📈 Quá Trình Phát Triển Năng Lực")
    
    history_df = pd.DataFrame(st.session_state.history)
    
    import plotly.graph_objects as go
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history_df['question_num'],
        y=history_df['theta'],
        mode='lines+markers',
        name='Năng lực (θ)',
        line=dict(color='royalblue', width=3),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        xaxis_title="Số câu hỏi",
        yaxis_title="Năng lực ước lượng (θ)",
        hovermode='x unified',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Bảng chi tiết lịch sử
    st.markdown("### 📋 Chi Tiết Các Câu Hỏi")
    
    if 'source' in history_df.columns:
        display_df = history_df[['question_num', 'subject', 'topic', 'difficulty', 'source', 'your_answer', 'correct_answer', 'is_correct', 'theta']].copy()
        display_df.columns = ['Câu số', 'Môn học', 'Chủ đề', 'Độ khó', 'Nguồn', 'Đáp án của bạn', 'Đáp án đúng', 'Kết quả', 'Năng lực']
    else:
        display_df = history_df[['question_num', 'subject', 'topic', 'difficulty', 'your_answer', 'correct_answer', 'is_correct', 'theta']].copy()
        display_df.columns = ['Câu số', 'Môn học', 'Chủ đề', 'Độ khó', 'Đáp án của bạn', 'Đáp án đúng', 'Kết quả', 'Năng lực']
    
    display_df['Kết quả'] = display_df['Kết quả'].apply(lambda x: '✅' if x else '❌')
    display_df['Độ khó'] = display_df['Độ khó'].apply(lambda x: f"{x:.2f}")
    display_df['Năng lực'] = display_df['Năng lực'].apply(lambda x: f"{x:.3f}")
    
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    # Nút làm lại
    st.divider()
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("🔄 Làm Lại Bài Kiểm Tra", type="primary", use_container_width=True):
            # Reset session state
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

# ============ SIDEBAR ============

with st.sidebar:
    st.markdown("## ℹ️ Thông Tin")
    
    # Hiển thị trạng thái Gemini với debug info
    st.markdown("### 🤖 AI Status")
    
    # Debug info
    with st.expander("🔍 Debug Info"):
        st.code(f"""
GENAI_AVAILABLE: {GENAI_AVAILABLE}
client: {client}
Status: {gemini_init_status}
        """)
    
    if GENAI_AVAILABLE and client is not None:
        st.success("✅ **AI Connected**")
        st.caption("🔗 Gemini API")
        st.caption(f"🤖 Model: {GEMINI_MODEL}")
        st.caption("💡 LLM sẽ sinh câu hỏi khi cần")
    else:
        st.error("⚠️ **AI Not Available**")
        st.caption(f"Status: {gemini_init_status}")
        st.caption("Chỉ dùng Question Bank (200 câu)")
    
    st.divider()
    
    st.info("""
    **Hệ thống CAT (Computerized Adaptive Testing)**
    
    Sử dụng mô hình IRT 3PL để:
    - Ước lượng năng lực sinh viên (θ)
    - Chọn câu hỏi tối ưu
    - Điều chỉnh độ khó thích ứng
    """)
    
    if st.session_state.test_started and not st.session_state.test_finished:
        st.markdown("### 📊 Thống Kê")
        
        # Tính số câu từ item bank gốc (đã lọc theo môn học nếu cần)
        if st.session_state.selected_subject and st.session_state.selected_subject != "Tất cả các môn":
            original_bank_size = len(st.session_state.item_bank_original[
                st.session_state.item_bank_original['subject'] == st.session_state.selected_subject
            ])
        else:
            original_bank_size = len(st.session_state.item_bank_original)
        
        # Đếm số câu từ Question Bank (không phải LLM)
        questions_from_bank = sum(
            1 for item_id in st.session_state.test_system.administered_items_id 
            if item_id in st.session_state.item_bank_original.index
        )
        
        st.write(f"**Question Bank gốc:** {original_bank_size} câu")
        st.write(f"**Đã hỏi từ Bank:** {questions_from_bank} câu")
        st.write(f"**Còn lại trong Bank:** {original_bank_size - questions_from_bank} câu")
        
        # Hiển thị số câu sinh từ LLM nếu có
        llm_questions = len(st.session_state.test_system.administered_items_id) - questions_from_bank
        if llm_questions > 0:
            st.write(f"**Câu sinh từ AI:** {llm_questions} câu 🤖")
