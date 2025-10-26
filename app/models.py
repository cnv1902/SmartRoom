from io import BytesIO
import cv2
from flask import session
from gtts import gTTS
import numpy as np
import pygame
from . import db
import face_recognition
import os
from werkzeug.security import generate_password_hash
from sqlalchemy import Column, Date, Float, ForeignKey, Integer, String, Boolean, Identity, Text, Time, Unicode, func
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.types import PickleType
from sqlalchemy.orm import relationship, column_property, object_session
from datetime import date, datetime

Base = declarative_base()

class Class(db.Model):
    __tablename__ = 'Tbl_class'
    class_id = Column(Integer, primary_key=True, autoincrement=True)
    class_name = Column(Unicode(200), nullable=False)  # Đồng bộ với SQL
    number_of_student = Column(Integer)

class Account(db.Model):
    __tablename__ = 'Tbl_accounts'
    account_id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(30), unique=True, nullable=False)
    password = Column(String(50), nullable=False) 

    def set_password(self, password):
        self.password = generate_password_hash(password)

    def check_password(self, password):
        return self.password.split() == password.split()
    
class Course(db.Model):
    __tablename__ = 'Tbl_courses'
    course_id = Column(Integer, primary_key=True, autoincrement=True)
    course_name = Column(Unicode(200), nullable=False)
    exam_type = Column(Integer)
    number_of_credits = Column(Integer)

class Room(db.Model):
    __tablename__ = 'tbl_rooms'
    room_id = Column(Integer, primary_key=True, autoincrement=True)
    room_name = Column(String(50))
    capacity = Column(Integer, nullable=False)

class ExamShift(db.Model):
    __tablename__ = 'tbl_exam_shift'
    exam_shift_id = Column(Integer, primary_key=True, autoincrement=True)
    shift_name = Column(String(4))
    start_time = Column(Time)

class Student(db.Model):
    __tablename__ = 'Tbl_students'
    student_id = Column(Integer, primary_key=True, autoincrement=True)
    student_code = Column(String(20), nullable=False)
    student_identifier = Column(String(20), nullable=False)
    full_name = Column(Unicode(100), nullable=False)  # Tăng kích thước để đồng bộ với SQL
    class_id = Column(Integer, ForeignKey('Tbl_class.class_id'), nullable=False)
    date_of_birth = Column(Date)
    gender = Column(Integer)
    email = Column(String(100))
    phone = Column(String(15))
    image_path = Column(String(500))  # Đồng bộ với SQL

    @property
    def is_authenticated(self):
        session = object_session(self)
        if session is None:
            session = db.session
        return session.query(FaceEncoding).filter_by(student_id=self.student_id).count() > 0

class RegisterStudy(db.Model):
    __tablename__ = 'tbl_register_study'
    register_id = Column(Integer, primary_key=True)
    student_id = Column(Integer, ForeignKey('Tbl_students.student_id'), nullable=False)
    course_id = Column(Integer, ForeignKey('Tbl_courses.course_id'), nullable=False)
    register_day = Column(Date, nullable=False, default=date.today)
    student = relationship('Student', backref='registrations')
    course = relationship('Course', backref='registrations')
    exam_schedules = relationship('ExamSchedule', backref='registration')

class ExamManagement(db.Model):
    __tablename__ = 'tbl_exam_management'
    exam_id = Column(Integer, primary_key=True, autoincrement=True)
    exam_name = Column(Unicode(200), nullable=False)
    date_start = Column(Date)

class ExamSchedule(db.Model):
    __tablename__ = 'tbl_exam_schedule'
    exam_schedule_id = Column(Integer, primary_key=True, autoincrement=True)
    exam_id = Column(Integer, ForeignKey('tbl_exam_management.exam_id'))
    room_id = Column(Integer, ForeignKey('tbl_rooms.room_id'))
    exam_day = Column(Date)
    exam_shift_id = Column(Integer, ForeignKey('tbl_exam_shift.exam_shift_id'))
    register_id = Column(Integer, ForeignKey('tbl_register_study.register_id'))
    status = Column(Boolean, default=False)

class FaceEncoding(db.Model):
    __tablename__ = 'face_encodings'
    student_id = db.Column(db.Integer, db.ForeignKey('Tbl_students.student_id'), primary_key=True)
    encoding_id = db.Column(db.Integer, primary_key=True)
    encoding = db.Column(db.LargeBinary)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    student = db.relationship('Student', backref='face_encodings')

def distance_face(face_encodings):
    known_faces = Student.query.all()
    results = []
    for face_encoding in face_encodings:
        face_distances = []
        for known_face in known_faces:
            face_encoding_obj = FaceEncoding.query.filter_by(student_id=known_face.student_id).first()
            if not face_encoding_obj or not face_encoding_obj.encoding:
                continue
            distance = face_recognition.face_distance([np.frombuffer(face_encoding_obj.encoding)], face_encoding)[0]
            face_distances.append((known_face, distance))
        face_distances.sort(key=lambda x: x[1])
        if face_distances and face_distances[0][1] < 0.4:
            results.append(face_distances[0][0])
        else:
            results.append(Student(full_name="Không xác định"))
    return results

def save_face(image_path, id):
    image = face_recognition.load_image_file(image_path)
    face_encodings = face_recognition.face_encodings(image)
    if not face_encodings:
        return False, "No face found in the image"
    face_encoding = face_encodings[0]
    student = Student.query.get(id)
    if student is None:
        return False, f"Student with id {id} not found"
    filename = os.path.basename(image_path)
    face_encoding_obj = FaceEncoding(student_id=student.student_id, encoding=face_encoding.tobytes())
    db.session.add(face_encoding_obj)
    student.image_path = os.path.join("static/uploads/", filename)
    db.session.commit()
    return True, "Face encoding updated successfully"

def play_audio(text):
    print(f"Phát âm thanh: {text}")
    try:
        pygame.mixer.pre_init(44100, -16, 2, 2048)
        pygame.mixer.init()
        tts = gTTS(text=text, lang="vi")
        audio_buffer = BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        pygame.mixer.music.load(audio_buffer, "mp3")
        pygame.mixer.music.play()
        print("Bắt đầu phát âm thanh")
        while pygame.mixer.music.get_busy():
            continue
        print("Kết thúc phát âm thanh")
    except Exception as e:
        print(f"Lỗi phát âm thanh: {e}")