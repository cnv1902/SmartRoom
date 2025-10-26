import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import math
import queue
import threading
from sqlalchemy.types import DateTime
from flask_sqlalchemy import SQLAlchemy
import requests
from ultralytics import YOLO
from .models import Class, Course, ExamManagement, ExamSchedule, RegisterStudy, Room, distance_face, play_audio, ExamShift
import face_recognition
from flask import Blueprint, Response, json, render_template, request, redirect, url_for, current_app, jsonify
from gtts import gTTS
import numpy as np
from werkzeug.utils import secure_filename
import os
from .models import save_face
from . import db
from PIL import Image
import cv2
import io
import tempfile
import time
import pandas as pd
from .models import Student
from sqlalchemy import and_, cast, inspect, text
import json
from json.decoder import JSONDecodeError
from PIL import Image, ImageDraw, ImageFont

view = Blueprint('view', __name__)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def allowed_video_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS

@view.route('/')
def index():
    return render_template('index.html')

from .models import FaceEncoding
import uuid

@view.route('/add_face', methods=['POST'])
def add_face():
    if 'file' not in request.files:
        return jsonify({"success": False, "message": "Không tìm thấy file."})
    files = request.files.getlist('file')
    student_id = request.form.get("student_id")
    if not files or files[0].filename == '':
        return jsonify({"success": False, "message": "File không hợp lệ."})

    encodings_saved = 0
    failed_images = []
    debug_dir = os.path.join(current_app.root_path, "debug_faces")
    os.makedirs(debug_dir, exist_ok=True)
    debug_saved_files = []

    for idx, file in enumerate(files):
        filename = secure_filename(file.filename)
        filepath = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        debug_filename = f"{student_id}_{int(time.time())}_{idx+1}_{filename}"
        debug_path = os.path.join(debug_dir, debug_filename)
        try:
            with open(filepath, "rb") as src, open(debug_path, "wb") as dst:
                dst.write(src.read())
            debug_saved_files.append(debug_path)
        except Exception as e:
            pass

        image = face_recognition.load_image_file(filepath)
        if len(image.shape) == 2 or image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        face_encodings = face_recognition.face_encodings(image)
        if face_encodings:
            for encoding in face_encodings:
                max_id = db.session.query(db.func.max(FaceEncoding.encoding_id)).filter_by(student_id=student_id).scalar()
                encoding_id = (max_id or 0) + 1
                face_encoding = FaceEncoding(
                    student_id=student_id,
                    encoding=encoding.tobytes(),
                    encoding_id=encoding_id
                )
                db.session.add(face_encoding)
                encodings_saved += 1
        else:
            failed_images.append(filename)
        os.remove(filepath)
    db.session.commit()
    if encodings_saved == 0:
        return jsonify({
            "success": False,
            "message": "Không tìm thấy khuôn mặt trong các ảnh đã tải lên.",
            "debug_files": debug_saved_files
        })
    return jsonify({
        "success": True,
        "message": f"Đã lưu {encodings_saved} mẫu khuôn mặt.",
        "failed_images": failed_images,
        "debug_files": debug_saved_files
    })

@view.route('/add_student', methods=['POST'])
def add_student():
    name = request.form.get('name')
    student_code = request.form.get('student_code')
    student_identifier = request.form.get('student_identifier')
    email = request.form.get('email')
    phone = request.form.get('phone')
    new_student = Student(
        name=name,
        student_code=student_code,
        student_identifier=student_identifier,
        email=email,
        phone=phone
    )
    db.session.add(new_student)
    db.session.commit()
    return redirect(url_for('view.student_mng'))

@view.route('/add_class_file', methods=['POST'])
def add_class_file():
    if 'file' not in request.files:
        return jsonify({"success": False, "message": "Không tìm thấy file!"})
    file = request.files['file']
    try:
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file, encoding="utf-8", dtype=str)
        elif file.filename.endswith('.xlsx'):
            df = pd.read_excel(file, dtype=str)
        else:
            return jsonify({"success": False, "message": "Chỉ chấp nhận file .xlsx hoặc .csv!"})
        
        df.columns = df.columns.str.strip().str.lower()
        required_columns = {"name"}
        if not required_columns.issubset(df.columns):
            return jsonify({"success": False, "message": "File thiếu cột 'name'!"})
        df.rename(columns={"name": "class_name"}, inplace=True)
        added_count = 0
        for _, row in df.iterrows():
            try:
                class_name = str(row["class_name"]).strip()
                if not class_name or class_name.lower() == 'nan':
                    continue
                existing_class = Class.query.filter_by(class_name=class_name).first()
                if existing_class:
                    continue
                _class = Class(
                    class_name=class_name,
                    number_of_student=0
                )
                db.session.add(_class)
                added_count += 1
            except Exception as e:
                raise e
        try:
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            return jsonify({"success": False, "message": f"Lỗi khi lưu vào database: {str(e)}"})
        message = f"Thêm {added_count} lớp thành công!" if added_count > 0 else "Không có lớp mới nào được thêm vào!"
        return jsonify({"success": True, "message": message})
    except Exception as e:
        db.session.rollback()
        return jsonify({"success": False, "message": f"Lỗi khi lưu vào database: {str(e)}"})

@view.route('/add_student_file', methods=['POST'])
def add_student_file():
    if 'file' not in request.files:
        return jsonify({"success": False, "message": "Không tìm thấy file!"})
    
    file = request.files['file']
    if file.filename.endswith('.csv'):
        df = pd.read_csv(file, encoding="utf-8", dtype=str)
    elif file.filename.endswith('.xlsx'):
        df = pd.read_excel(file, header=None, dtype=str)
    else:
        return jsonify({"success": False, "message": "Chỉ chấp nhận file .xlsx hoặc .csv!"})
    
    class_name = df.iloc[0, 0]
    df.columns = df.iloc[1].astype(str).str.strip().str.lower()
    df = df.iloc[2:].reset_index(drop=True)
    required_columns = {"name", "code", "identifier", "phone", "email", "gender"}
    if not required_columns.issubset(df.columns):
        return jsonify({"success": False, "message": "File thiếu các cột bắt buộc!"})
    df.rename(columns={
        "name": "full_name",
        "code": "student_code",
        "identifier": "student_identifier",
        "phone": "phone",
        "email": "email",
        "gender": "gender",
        "birth": "date_of_birth"
    }, inplace=True)
    try:
        class_id = None
        for _class in Class.query.all():
            if _class.class_name == class_name:
                class_id = _class.class_id
                break
        if class_id is None:
            return jsonify({"success": False, "message": "Lớp không tồn tại!"})
        inserted = 0
        for _, row in df.iterrows():
            existing_student = db.session.query(Student).filter_by(student_code=row["student_code"]).first()
            if existing_student:
                continue
            student = Student(
                full_name=row["full_name"] if pd.notna(row["full_name"]) else None,
                student_code=row["student_code"] if pd.notna(row["student_code"]) else None,
                student_identifier=row["student_identifier"] if pd.notna(row["student_identifier"]) else None,
                class_id=class_id,
                gender=1 if str(row["gender"]).strip().lower() in ["nam", "male"] else 
                       0 if str(row["gender"]).strip().lower() in ["nữ", "female"] else None,
                email=row["email"] if pd.notna(row["email"]) else None,
                phone=str(row["phone"]) if pd.notna(row["phone"]) else None,
                date_of_birth=pd.to_datetime(row["date_of_birth"], errors='coerce').date() if pd.notna(row["date_of_birth"]) else None,
            )
            if student.phone is not None and student.phone[0] == "'":
                student.phone = "0" + student.phone[1:]
            elif student.phone is not None and student.phone[0] != "0":
                student.phone = "0" + student.phone
            if student.student_identifier is not None and student.student_identifier[0] == "'":
                student.student_identifier = "0" + student.student_identifier[1:]
            elif student.student_identifier is not None and student.student_identifier[0] != "0":
                student.student_identifier = "0" + student.student_identifier
            db.session.add(student)
            inserted += 1
        db.session.query(Class).filter_by(class_id=class_id).update({"number_of_student": Class.number_of_student + inserted})
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        return jsonify({"success": False, "message": f"Lỗi khi lưu vào database: {str(e)}"})
    return jsonify({"success": True, "message": "Thêm sinh viên thành công!"})

@view.route('/add_course_file', methods=['POST'])
def add_course_file():
    if 'file' not in request.files:
        return jsonify({"success": False, "message": "Không tìm thấy file!"})
    file = request.files['file']
    if file.filename.endswith('.csv'):
        df = pd.read_csv(file, encoding="utf-8", dtype=str)
    elif file.filename.endswith('.xlsx'):
        df = pd.read_excel(file, dtype=str)
    else:
        return jsonify({"success": False, "message": "Chỉ chấp nhận file .xlsx hoặc .csv!"})
    df.columns = df.columns.astype(str).str.strip().str.lower()
    required_columns = {"name", "numberofcredits", "type"}
    if not required_columns.issubset(df.columns):
        return jsonify({"success": False, "message": "File thiếu cột cần thiết!"})
    df.rename(columns={
        "name": "course_name",
        "numberofcredits": "number_of_credits",
        "type": "exam_type",
        }, inplace=True)
    added_count = 0
    for _, row in df.iterrows():
        try:
            course_name = str(row["course_name"]).strip()
            number_of_credits = int(str(row["number_of_credits"]).strip())
            exam_type = int(str(row["exam_type"]).strip())
            _course = Course(
                course_name=course_name,
                number_of_credits=number_of_credits,
                exam_type=exam_type
            )
            db.session.add(_course)
            added_count += 1
        except Exception as e:
            raise e
    try:
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        return jsonify({"success": False, "message": f"Lỗi khi lưu vào database: {str(e)}"})
    message = f"Thêm {added_count} học phần thành công!" if added_count > 0 else "Không có học phần mới nào được thêm vào!"
    return jsonify({"success": True, "message": message})

@view.route('/add_exam', methods=['POST'])
def add_exam():
    exam_name = request.form.get('exam_name')
    date_start = request.form.get('date_start')
    date_start = datetime.strptime(date_start, "%Y-%m-%d")
    newExam = ExamManagement(
        exam_name=exam_name,
        date_start=date_start
    )
    db.session.add(newExam)
    db.session.commit()
    return redirect("/exam_mng")

@view.route('/register_study_file', methods=['POST'])
def register_study_file():
    if 'file' not in request.files:
        return jsonify({"success": False, "message": "Không tìm thấy file!"})
    file = request.files['file']
    if file.filename.endswith('.csv'):
        df = pd.read_csv(file, encoding="utf-8", dtype=str)
    elif file.filename.endswith('.xlsx'):
        df = pd.read_excel(file, dtype=str)
    else:
        return jsonify({"success": False, "message": "Chỉ chấp nhận file .xlsx hoặc .csv!"})
    df.columns = df.columns.astype(str).str.strip().str.lower()
    required_columns = {"student", "course"}
    if not required_columns.issubset(df.columns):
        return jsonify({"success": False, "message": "File thiếu cột cần thiết!"})
    df.rename(columns={
        "student": "student_id",
        "course": "course_id",
        }, inplace=True)
    added_count = 0
    for _, row in df.iterrows():
        try:
            student_id = int(str(row["student_id"]).strip())
            course_id = int(str(row["course_id"]).strip())
            _register = RegisterStudy(
                student_id=student_id,
                course_id=course_id,
                register_day=date.today()
            )
            db.session.add(_register)
            added_count += 1
        except Exception as e:
            raise e
    try:
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        return jsonify({"success": False, "message": f"Lỗi khi lưu vào database: {str(e)}"})
    message = f"Thêm {added_count} đăng ký học phần thành công!" if added_count > 0 else "Không có đăng ký học phần mới nào được thêm vào!"
    return jsonify({"success": True, "message": message})

@view.route('/recognize', methods=['GET', 'POST'])
def recognize():
    if request.method == 'GET':
        return render_template('recognize.html')
    if 'file' not in request.files:
        return jsonify({"message": "Lỗi: Không tìm thấy file!", "success": False})
    file = request.files['file']
    if file.filename == '':
        return jsonify({"message": "Lỗi: File không hợp lệ!", "success": False})
    if file and allowed_file(file.filename):
        image_data = file.read()
        image = Image.open(io.BytesIO(image_data))
        image_array = np.array(image)
        face_encodings = face_recognition.face_encodings(image_array)
        print(f"Số khuôn mặt tìm thấy: {len(face_encodings)}")
        if not face_encodings:
            return jsonify({"success": False, "message": "Không tìm thấy khuôn mặt."})
        face_encoding = face_encodings[0]

        students = Student.query.all()
        best_match = None
        best_distance = float('inf')
        for student in students:
            encodings = [np.frombuffer(fe.encoding) for fe in student.face_encodings]
            if not encodings:
                print(f"Sinh viên {student.student_id} không có encoding")
                continue
            avg_encoding = np.mean(encodings, axis=0)
            distance = face_recognition.face_distance([avg_encoding], face_encoding)[0]
            print(f"Khoảng cách với sinh viên {student.student_id}: {distance}")
            if distance < best_distance:
                best_distance = distance
                best_match = student

        if best_match and best_distance <= 0.6:
            print(f"Nhận diện sinh viên: {best_match.student_id}, khoảng cách: {best_distance}")
            today = datetime.today().date()
            exam_schedule = db.session.query(
                ExamSchedule, ExamShift, Room
            ).join(
                ExamShift, ExamSchedule.exam_shift_id == ExamShift.exam_shift_id
            ).join(
                Room, ExamSchedule.room_id == Room.room_id
            ).join(
                RegisterStudy, ExamSchedule.register_id == RegisterStudy.register_id
            ).filter(
                RegisterStudy.student_id == best_match.student_id,
                ExamSchedule.exam_day == today
            ).first()
            schedule_info = None
            if exam_schedule:
                schedule, shift, room = exam_schedule
                schedule_info = {
                    "exam_day": schedule.exam_day.strftime('%Y-%m-%d'),
                    "shift_name": shift.shift_name,
                    "start_time": shift.start_time.strftime('%H:%M') if shift.start_time else None,
                    "room_name": room.room_name
                }
            return jsonify({
                "success": True,
                "student": {
                    "student_id": best_match.student_id,
                    "full_name": best_match.full_name,
                    "student_code": best_match.student_code,
                    "confidence": 1 - best_distance,
                    "exam_schedule": schedule_info
                }
            })
        else:
            return jsonify({"success": False, "message": "Không tìm thấy khuôn mặt phù hợp."})
    return jsonify({"success": False, "message": "Lỗi tải ảnh lên"})

@view.route('/recognize_video', methods=['GET', 'POST'])
def recognize_video():
    if request.method == 'GET':
        return render_template('recognize_video.html')
    if 'video' not in request.files:
        print("Recognize video.")
        return jsonify({"message": "Lỗi: Không tìm thấy file!", "success": False})
    video_file = request.files['video']
    if video_file.filename == '':
        return jsonify({"message": "Lỗi: File không hợp lệ!", "success": False})
    if video_file and allowed_video_file(video_file.filename):
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_video:
                video_file.save(temp_video.name)
                video_path = temp_video.name
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_time = 1000
            frame_index = 0
            while cap.isOpened():
                cap.set(cv2.CAP_PROP_POS_MSEC, frame_index * frame_time)
                ret, frame = cap.read()
                if not ret:
                    break
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_encodings = face_recognition.face_encodings(rgb_frame)
                if not face_encodings:
                    frame_index += 1
                    continue
                results = distance_face(face_encodings)
                student = results[0]
                today = datetime.today().date()
                this_time = datetime.now().time()

                examschedule = ExamSchedule.query.join(
                    RegisterStudy, RegisterStudy.register_id == ExamSchedule.register_id
                ).join(
                    ExamShift, ExamShift.exam_shift_id == ExamSchedule.exam_shift_id
                ).filter(
                    RegisterStudy.student_id == student.student_id,
                    ExamSchedule.status == False,
                    ExamSchedule.exam_day == today,
                    ExamShift.start_time <= this_time,
                    text("DATEDIFF(MINUTE, tbl_exam_shift.start_time, CAST(GETDATE() AS TIME)) <= 15")
                ).first()
                if student.full_name == "Không xác định":
                    message = "Không xác định"
                    student_data = {
                        "full_name": "Không xác định",
                    }
                else:
                    message = f"Xin chào! {student.full_name}."
                    for class_ in Class.query.all():
                        if class_.class_id == student.class_id:
                            class_name = class_.class_name
                            break
                    student_data = {
                        "student_id": student.student_id,
                        "full_name": student.full_name,
                        "student_code": student.student_code,
                        "student_identifier": student.student_identifier,
                        "email": student.email if student.email else "NULL",
                        "gender": "Nam" if student.gender == 1 else "Nữ",
                        "class_name": class_name,
                        "phone": student.phone if student.phone else "NULL",
                        "image_path": student.image_path if student.image_path else "NULL",
                    }
                if examschedule:
                    examschedule.status = True
                    db.session.commit()
                    threading.Thread(target=play_audio, args=(message,), daemon=True).start()
                return jsonify({"success": True, "student": student_data})
            cap.release()
            return render_template('recognize_video.html')
        except Exception as e:
            return jsonify({"success": False, "message": f"Lỗi xử lý: {str(e)}"})
    return jsonify({"message": "Lỗi up video!", "success": False})

model = YOLO("yolov8n.pt")
from deep_sort_realtime.deepsort_tracker import DeepSort 
tracker = DeepSort(max_age=30)

camera = None
auth_camera = None
camera_lock = threading.Lock()
auth_camera_lock = threading.Lock()

def generate_auth_frames():
    while recognition_running:
        with auth_camera_lock:
            ret, frame = auth_camera.read()
            if not ret or frame is None:
                print("Không thể đọc khung hình từ camera!")
                continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n\r\n')

face_recognition_thread = None
recognition_running = False
student_info_lock = threading.Lock()

def process_face_recognition_auth():
    global recognition_running
    last_request_time = 0
    while recognition_running:
        with auth_camera_lock:
            ret, frame = auth_camera.read()
            if not ret or frame is None:
                print("Không thể đọc khung hình từ camera")
                continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
        print(f"Số khuôn mặt phát hiện: {len(faces)}")
        current_time = time.time()
        if len(faces) > 0 and (current_time - last_request_time) >= 0.5:
            last_request_time = current_time
            print("Gửi yêu cầu nhận diện đến /recognize")
            _, buffer = cv2.imencode('.jpg', frame)
            encoded_image = base64.b64encode(buffer).decode('utf-8')
            try:
                response = requests.post(
                    'http://localhost:5000/recognize',
                    files={'file': ('face.jpg', base64.b64decode(encoded_image), 'image/jpeg')}
                )
                print(f"Phản hồi từ /recognize: {response.status_code}, {response.text}")
                if response.status_code == 200:
                    try:
                        data = response.json()
                        if data.get('success') and 'student' in data:
                            student_data = data["student"]
                            student_id = student_data.get("student_id")
                            full_name = student_data.get("full_name")
                            message = f"Xin chào {full_name}."
                            threading.Thread(target=play_audio, args=(message,), daemon=True).start()

                            # Truy vấn lịch thi hôm nay của sinh viên
                            today = datetime.today().date()
                            current_time = datetime.now().time()
                            exam_schedule = db.session.query(
                                ExamSchedule, ExamShift, Room
                            ).join(
                                ExamShift, ExamSchedule.exam_shift_id == ExamShift.exam_shift_id
                            ).join(
                                Room, ExamSchedule.room_id == Room.room_id
                            ).join(
                                RegisterStudy, ExamSchedule.register_id == RegisterStudy.register_id
                            ).filter(
                                RegisterStudy.student_id == student_id,
                                ExamSchedule.exam_day == today,
                                ExamSchedule.status == False  # Chỉ lấy lịch chưa điểm danh
                            ).first()

                            if not exam_schedule:
                                message = "Bạn không có lịch thi ngày hôm nay."
                            else:
                                schedule, shift, room = exam_schedule
                                start_time = shift.start_time
                                start_datetime = datetime.combine(today, start_time)
                                current_datetime = datetime.combine(today, current_time)
                                time_diff = (current_datetime - start_datetime).total_seconds() / 60
                                
                                # Cập nhật status thành TRUE để đánh dấu điểm danh
                                schedule.status = True
                                db.session.commit()
                                print(f"Đã cập nhật status điểm danh cho sinh viên {student_id}, exam_schedule_id: {schedule.exam_schedule_id}")

                                if time_diff > 15:
                                    message = "Bạn đã đi quá giờ cho phép."
                                else:
                                    if room.room_id == 1:
                                        seat_number = student_id % 30 + 1
                                        message = f"Bạn ngồi ghế số {seat_number}."
                                    else:
                                        message = f"Bạn thi ở phòng {room.room_name}."
                            
                            threading.Thread(target=play_audio, args=(message,), daemon=True).start()

                            with student_info_lock:
                                with open("static/student_info.json", "w", encoding="utf-8") as f:
                                    json.dump(student_data, f, ensure_ascii=False, indent=4)
                                print(f"Đã lưu dữ liệu sinh viên: {student_data}")
                        else:
                            print("Nhận diện không thành công:", data.get('message'))
                    except JSONDecodeError as e:
                        print(f"Lỗi khi parse JSON: {e}")
                        print(f"Response content: {response.text}")
                        clear_student_info()
                    except Exception as e:
                        print(f"Lỗi xử lý dữ liệu: {e}")
                        db.session.rollback()
                        clear_student_info()
            except requests.exceptions.RequestException as e:
                print(f"Lỗi khi gửi request: {e}")
                clear_student_info()
        time.sleep(0.1)

track_id_to_student = {}
pending_recognition = {}
face_queue = queue.Queue()
monitor_recognition_running = False
monitor_face_recognition_thread = None
track_id_lock = threading.Lock()

def process_face_recognition_monitor(track_id, face_img):
    global track_id_to_student
    _, buffer = cv2.imencode('.jpg', face_img)
    encoded_image = base64.b64encode(buffer).decode('utf-8')
    try:
        response = requests.post(
            'http://localhost:5000/recognize',
            files={'file': ('face.jpg', base64.b64decode(encoded_image), 'image/jpeg')}
        )
        if response.status_code == 200:
            try:
                data = response.json()
                if data.get('success') and 'student' in data:
                    if "student_id" in data["student"] and "full_name" in data["student"]:
                        student_id, full_name = data["student"]["student_id"], data["student"]["full_name"]
                        with track_id_lock:
                            track_id_to_student[track_id] = (student_id, full_name)
                        print(f"Nhận diện thành công cho track_id {track_id}: {student_id}, {full_name}")
                    else:
                        print(f"Nhận diện thất bại cho track_id {track_id}: Dữ liệu không hợp lệ.")
                else:
                    print(f"Nhận diện thất bại cho track_id {track_id}: Dữ liệu không hợp lệ từ server.")
            except JSONDecodeError as e:
                print(f"Lỗi khi parse JSON (track_id {track_id}): {e}")
                print(f"Response content: {response.text}")
        else:
            print(f"Lỗi nhận diện (track_id {track_id}): Status code {response.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"Lỗi khi gửi request nhận diện (track_id {track_id}): {e}")

def generate_monitor_frames():
    global camera, track_id_to_student, pending_recognition, camera_lock
    target_fps = 15
    frame_interval = 1.0 / target_fps
    last_frame_time = 0

    while True:
        if camera is None:
            break
        try:
            start_time = time.time()
            with camera_lock:
                ret, frame = camera.read()
                if not ret:
                    break
                results = model(frame, conf=0.5)[0]
                detections = []
                for r in results.boxes.data.tolist():
                    x1, y1, x2, y2, score, class_id = r
                    if int(class_id) == 0 and score > 0.8:
                        detections.append(([x1, y1, x2, x2], score, None))
                tracked_people = tracker.update_tracks(detections, frame=frame)

                for track in tracked_people:
                    if not track.is_confirmed():
                        continue
                    track_id = track.track_id
                    x1, y1, x2, y2 = map(int, track.to_ltrb())
                    student_info = ("Unknown", "Unknown")
                    with track_id_lock:
                        student_info = track_id_to_student.get(track_id, ("Unknown", "Unknown"))
                    student_id, full_name = student_info
                    box_color = (0, 255, 0) if student_id != "Unknown" else (0, 0, 255)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                    pil_im = Image.fromarray(frame)
                    draw = ImageDraw.Draw(pil_im)
                    font = ImageFont.truetype("arial.ttf", 20, encoding="utf-8")
                    draw.text((x1, y1 - 20), f"ID: {student_id} - {full_name}", font=font, fill=box_color)
                    frame = np.array(pil_im)

                    face_img = frame[y1:y2, x1:x2]
                    if face_img.size > 0 and track_id not in track_id_to_student:
                        process_face_recognition_monitor(track_id, face_img)

                ret, buffer = cv2.imencode('.jpg', frame)
                frame_bytes = buffer.tobytes()

            elapsed = time.time() - start_time
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n\r\n')
        except Exception as e:
            print(f"Lỗi trong generate_monitor_frames: {e}")
            break

@view.route('/get_cameras', methods=['GET'])
def get_cameras():
    def check_camera(index):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            if ret:
                return index
        return None
    camera_list = []
    with ThreadPoolExecutor() as executor:
        results = executor.map(check_camera, range(10))
    camera_list = [r for r in results if r is not None]
    print(f"Available cameras: {camera_list}")
    return jsonify(camera_list)

def clear_student_info():
    try:
        with student_info_lock:
            with open("static/student_info.json", "w", encoding="utf-8") as f:
                json.dump({}, f, ensure_ascii=False, indent=4)
        return True
    except Exception as e:
        print(f"Lỗi khi xóa dữ liệu: {e}")
        return False

@view.route('/clear_student_info', methods=['POST'])
def clear_student_info_route():
    try:
        with student_info_lock:
            with open("static/student_info.json", "w", encoding="utf-8") as f:
                json.dump({}, f, ensure_ascii=False, indent=4)
        return jsonify({"success": True, "message": "Dữ liệu đã bị xóa"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@view.route('/recognize_camera', methods=['GET', 'POST'])
def recognize_camera():
    if request.method == 'GET':
        clear_student_info()
        return render_template('recognize_camera.html')

@view.route('/student_mng', methods=['GET', 'POST'])
def student_mng():
    inspector = inspect(db.engine)
    if not inspector.has_table("Tbl_students"):
        Student.__table__.create(db.engine)
    students = Student.query.all()
    if not inspector.has_table("Tbl_class"):
        Class.__table__.create(db.engine)
    _class = Class.query.filter(Class.number_of_student > 0).all()
    return render_template('student_mng.html', students=students, _class=_class)

@view.route('/courses_mng', methods=['GET', 'POST'])
def courses_mng():
    inspector = inspect(db.engine)
    if not inspector.has_table("Tbl_courses"):
        Course.__table__.create(db.engine)
    courses = Course.query.all()
    return render_template('courses_mng.html', courses=courses)

@view.route('/select_student_register', methods=['POST'])
def select_student_register():
    course_id = request.form.get('course_id', type=int)
    students = db.session.query(Student).join(RegisterStudy).filter(RegisterStudy.course_id == course_id).all()
    student_list = [
        {
            "full_name": s.full_name,
            "student_code": s.student_code,
            "date_of_birth": s.date_of_birth,
            "gender": s.gender
        }
        for s in students
    ]
    return jsonify(student_list)

@view.route("/filter_students", methods=["POST"])
def filter_students():
    data = request.get_json()
    class_id = int(data.get("class_id"))
    if class_id != 0:
        students = Student.query.filter_by(class_id=class_id).all()
        student_list = [{
            "student_id": student.student_id,
            "full_name": student.full_name,
            "student_code": student.student_code,
            "student_identifier": student.student_identifier,
            "class_id": student.class_id,
            "gender": student.gender,
            "email": student.email,
            "phone": student.phone,
            "face_encoding": bool(student.face_encodings)
        } for student in students]
    else:
        students = Student.query.all()
        student_list = [{
            "student_id": student.student_id,
            "full_name": student.full_name,
            "student_code": student.student_code,
            "student_identifier": student.student_identifier,
            "class_id": student.class_id,
            "gender": student.gender,
            "email": student.email,
            "phone": student.phone,
            "face_encoding": bool(student.face_encodings)
        } for student in students]
    return jsonify({"success": True, "students": student_list})

@view.route('/class_mng', methods=['GET'])
def class_mng():
    inspector = inspect(db.engine)
    if not inspector.has_table("Tbl_class"):
        Class.__table__.create(db.engine)
    _class = Class.query.all()
    return render_template('class_mng.html', _class=_class)

@view.route('/exam_mng', methods=['GET'])
def exam_mng():
    inspector = inspect(db.engine)
    if not inspector.has_table("tbl_exam_management"):
        ExamManagement.__table__.create(db.engine)
    _exam_mng = ExamManagement.query.all()
    return render_template('exam_mng.html', _exam_mng=_exam_mng)

@view.route('/room_allocation_exam', methods=['GET'])
def room_allocation_exam():
    last_exam = ExamManagement.query.order_by(ExamManagement.exam_id.desc()).first()
    rooms = Room.query.all()
    rooms_by_floor = {}
    for room in rooms:
        floor = room.room_name[:1]
        if floor not in rooms_by_floor:
            rooms_by_floor[floor] = []
        rooms_by_floor[floor].append(room)
    
    return render_template('room_allocation_exam.html', exam=last_exam, rooms_by_floor=rooms_by_floor)

@view.route('/allocation', methods=['POST'])
def allocation():
    current_exam = ExamManagement.query.order_by(ExamManagement.exam_id.desc()).first()
    if not current_exam:
        return jsonify({'success': False, 'message': 'Không tìm thấy kỳ thi nào'})
    selected_rooms = request.json.get('selected_rooms', [])
    if not selected_rooms:
        return jsonify({'success': False, 'message': 'Vui lòng chọn ít nhất một phòng thi'})
    total = 0
    for room_id in selected_rooms:
        room = Room.query.get(room_id)
        if room:
            total += int(room.capacity)
    registrations = RegisterStudy.query.join(Course).filter(Course.exam_type == 1).all()
    students_by_subject = {}
    for reg in registrations:
        if reg.course_id not in students_by_subject:
            students_by_subject[reg.course_id] = []
        students_by_subject[reg.course_id].append(reg)
    total_shifts_needed = 0
    for subject_id, students in students_by_subject.items():
        subject = Course.query.get(subject_id)
        total = 0
        for room_id in selected_rooms:
            room = Room.query.get(room_id)
            if room:
                total += int(room.capacity)
        total_shifts_needed += math.ceil(len(students) / total)
    day = math.ceil(total_shifts_needed/8)
    exam_shifts = ExamShift.query.order_by(ExamShift.exam_shift_id).all()
    allocation_result = []
    current_date = current_exam.date_start
    for current_day in range(1, day + 1):
        date_str = current_date.strftime('%Y-%m-%d')
        date_allocation = {
            'date': date_str,
            'shifts': []
        }
        for shift in exam_shifts:
            shift_allocation = {
                'shift': shift.exam_shift_id,
                'shift_name': shift.shift_name,
                'start_time': shift.start_time.strftime('%H:%M') if shift.start_time else None,
                'courses': []
            }
            for subject_id, students in students_by_subject.items():
                if not students:
                    continue
                subject = Course.query.get(subject_id)
                current_room_index = 0
                while students and current_room_index < len(selected_rooms):
                    room_id = selected_rooms[current_room_index]
                    room = Room.query.get(room_id)
                    room_capacity = room.capacity
                    room_students = students[:room_capacity]
                    students = students[room_capacity:]
                    students_by_subject[subject_id] = students
                    course_allocation = {
                        'name': subject.course_name,
                        'course_id': subject.course_id,
                        'students': [{
                            'code': Student.query.get(s.student_id).student_code,
                            'name': Student.query.get(s.student_id).full_name,
                            'room': room.room_name
                        } for s in room_students]
                    }
                    shift_allocation['courses'].append(course_allocation)
                    current_room_index += 1
                    if current_room_index == len(selected_rooms) and students:
                        break
                break
            date_allocation['shifts'].append(shift_allocation)
        allocation_result.append(date_allocation)
        current_date += timedelta(days=1)  
    print("Phân công phòng thi thành công")
    return jsonify({
        'success': True,
        'data': allocation_result
    })

@view.route('/get_shifts', methods=['GET'])
def get_shifts():
    try:
        shifts = ExamShift.query.order_by(ExamShift.exam_shift_id).all()
        shifts_data = [{
            'exam_shift_id': shift.exam_shift_id,
            'shift_name': shift.shift_name,
            'start_time': shift.start_time.strftime('%H:%M') if shift.start_time else None
        } for shift in shifts]
        return jsonify(shifts_data)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@view.route('/get_rooms', methods=['GET'])
def get_rooms():
    try:
        rooms = Room.query.all()
        rooms_data = [{
            'room_id': room.room_id,
            'room_name': room.room_name
        } for room in rooms]
        return jsonify(rooms_data)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@view.route('/save_allocation', methods=['POST'])
def save_allocation():
    try:
        data = request.get_json()
        allocation_data = data.get('allocation', [])
        
        print("Received allocation data:", allocation_data)
        
        current_exam = ExamManagement.query.order_by(ExamManagement.exam_id.desc()).first()
        if not current_exam:
            return jsonify({'success': False, 'message': 'Không tìm thấy kỳ thi nào'})

        ExamSchedule.query.filter_by(exam_id=current_exam.exam_id).delete()
        
        for date_data in allocation_data:
            exam_day = datetime.strptime(date_data['date'], '%Y-%m-%d').date()
            
            for shift_data in date_data['shifts']:
                exam_shift_id = shift_data['shift']
                
                for course_data in shift_data['courses']:
                    course_id = course_data['course_id']
                    
                    for student_data in course_data['students']:
                        register = RegisterStudy.query.join(Student).filter(
                            Student.student_code == student_data['code'],
                            RegisterStudy.course_id == course_id
                        ).first()
                        
                        if register:
                            room = Room.query.filter_by(room_name=student_data['room']).first()
                            if room:
                                exam_schedule = ExamSchedule(
                                    exam_id=current_exam.exam_id,
                                    room_id=room.room_id,
                                    exam_day=exam_day,
                                    exam_shift_id=exam_shift_id,
                                    register_id=register.register_id,
                                    status=False
                                )
                                db.session.add(exam_schedule)
        
        db.session.commit()
        return jsonify({
            'success': True,
            'message': 'Lưu lịch thi thành công!'
        })
    except Exception as e:
        db.session.rollback()
        print(f"Error saving allocation: {str(e)}")
        return jsonify({
            'success': False,
            'message': f'Lỗi khi lưu lịch thi: {str(e)}'
        })

@view.route('/exam_schedule_mng', methods=['GET'])
def exam_schedule_mng():
    return render_template('exam_schedule_mng.html')

@view.route('/get_exam_schedules', methods=['GET'])
def get_exam_schedules():
    try:
        current_exam = ExamManagement.query.order_by(ExamManagement.exam_id.desc()).first()
        if not current_exam:
            return jsonify({
                'success': False,
                'message': 'Không tìm thấy kỳ thi nào'
            })

        schedules = db.session.query(
            ExamSchedule,
            ExamShift,
            Room,
            Student,
            Course
        ).join(
            ExamShift, ExamSchedule.exam_shift_id == ExamShift.exam_shift_id
        ).join(
            Room, ExamSchedule.room_id == Room.room_id
        ).join(
            RegisterStudy, ExamSchedule.register_id == RegisterStudy.register_id
        ).join(
            Student, RegisterStudy.student_id == Student.student_id
        ).join(
            Course, RegisterStudy.course_id == Course.course_id
        ).filter(
            ExamSchedule.exam_id == current_exam.exam_id
        ).order_by(
            ExamSchedule.exam_day,
            ExamSchedule.exam_shift_id
        ).all()

        schedules_data = []
        for schedule, shift, room, student, course in schedules:
            schedules_data.append({
                'exam_day': schedule.exam_day.strftime('%Y-%m-%d'),
                'shift_name': shift.shift_name,
                'start_time': shift.start_time.strftime('%H:%M') if shift.start_time else None,
                'room_name': room.room_name,
                'student_code': student.student_code,
                'student_name': student.full_name,
                'course_name': course.course_name,
                'status': schedule.status
            })

        return jsonify({
            'success': True,
            'data': schedules_data
        })
    except Exception as e:
        print(f"Error fetching exam schedules: {str(e)}")
        return jsonify({
            'success': False,
            'message': f'Lỗi khi lấy dữ liệu lịch thi: {str(e)}'
        })

@view.route('/get_student_info', methods=['GET'])
def get_student_info():
    try:
        with open("static/student_info.json", "r", encoding="utf-8") as f:
            student_data = json.load(f)
        return jsonify({"success": True, "student": student_data})
    except Exception:
        print("Không mở được")
        return jsonify({"success": False, "message": "Chưa có dữ liệu sinh viên"})

@view.route('/start_auth_camera', methods=['POST'])
def start_auth_camera():
    global auth_camera
    try:
        data = request.get_json()
        device_id = data.get('deviceId')
        
        with auth_camera_lock:
            if auth_camera is not None:
                auth_camera.release()
                auth_camera = None
            auth_camera = cv2.VideoCapture(int(device_id))
            if not auth_camera.isOpened():
                return jsonify({
                    'success': False,
                    'message': 'Không thể mở camera xác thực'
                })
                
            auth_camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            auth_camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            auth_camera.set(cv2.CAP_PROP_FPS, 30)
            
            return jsonify({
                'success': True,
                'message': 'Đã khởi động camera xác thực thành công'
            })
    except Exception as e:
        with auth_camera_lock:
            if auth_camera is not None:
                auth_camera.release()
                auth_camera = None
        return jsonify({
            'success': False,
            'message': str(e)
        })

@view.route('/start_monitor_camera', methods=['POST'])
def start_monitor_camera():
    global camera
    try:
        data = request.get_json()
        device_id = data.get('deviceId')
        
        with camera_lock:
            if camera is not None:
                camera.release()
                camera = None
            camera = cv2.VideoCapture(int(device_id))
            if not camera.isOpened():
                return jsonify({
                    'success': False,
                    'message': 'Không thể mở camera theo dõi'
                })
                
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
            
            return jsonify({
                'success': True,
                'message': 'Đã khởi động camera theo dõi thành công'
            })
    except Exception as e:
        with camera_lock:
            if camera is not None:
                camera.release()
                camera = None
        return jsonify({
            'success': False,
            'message': str(e)
        })

@view.route('/stop_auth_camera', methods=['POST'])
def stop_auth_camera():
    global auth_camera
    with auth_camera_lock:
        if auth_camera is not None:
            auth_camera.release()
            auth_camera = None
    global recognition_running
    recognition_running = False
    return jsonify({'success': True})

@view.route('/stop_monitor_camera', methods=['POST'])
def stop_monitor_camera():
    global camera
    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None
    return jsonify({'success': True})

@view.route('/auth_video_feed')
def auth_video_feed():
    global face_recognition_thread, recognition_running
    if not recognition_running:
        recognition_running = True
        face_recognition_thread = threading.Thread(target=process_face_recognition_auth, daemon=True)
        face_recognition_thread.start()
    return Response(generate_auth_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@view.route('/monitor_video_feed')
def monitor_video_feed():
    global monitor_recognition_running, monitor_face_recognition_thread
    if not monitor_recognition_running:
        monitor_recognition_running = True
        monitor_face_recognition_thread = threading.Thread(target=process_face_recognition_monitor, daemon=True)
        monitor_face_recognition_thread.start()
    return Response(generate_monitor_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@view.route('/student_info_stream')
def student_info_stream():
    def generate():
        while True:
            try:
                with open("static/student_info.json", "r", encoding="utf-8") as f:
                    data = json.load(f)
                    yield f"data: {json.dumps(data)}\n\n"
            except Exception:
                yield "data: {}\n\n"
            time.sleep(1)
    return Response(generate(), mimetype='text/event-stream')