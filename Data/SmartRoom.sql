CREATE DATABASE SmartRoom

GO

USE SmartRoom

GO

CREATE TABLE Tbl_class(
	class_id INT IDENTITY(1,1) PRIMARY KEY,
	class_name NVARCHAR(200) NOT NULL,
	number_of_student INT
);

GO

CREATE TABLE Tbl_accounts(
	account_id INT IDENTITY(1,1) PRIMARY KEY,
	username VARCHAR(30),
	password VARCHAR(50)
);

GO

INSERT INTO Tbl_accounts VALUES
('admin', '1')

GO

CREATE TABLE Tbl_courses (
    course_id INT IDENTITY(1,1) PRIMARY KEY,
    course_name NVARCHAR(200) NOT NULL,
	exam_type INT,
	number_of_credits INT,
);

GO

CREATE TABLE Tbl_rooms (
    room_id INT IDENTITY(1,1) PRIMARY KEY,
    room_name VARCHAR(50),
    capacity INT CHECK (capacity > 0)
);

INSERT INTO Tbl_rooms (room_name, capacity) VALUES
('KT. 201', 25), ('KT. 202', 25), ('KT. 203', 25), ('KT. 204', 25),
('KT. 205', 25), ('KT. 206', 25), ('KT. 207', 25), ('KT. 208', 25),
('KT. 301', 25), ('KT. 302', 25), ('KT. 303', 25), ('KT. 304', 25),
('KT. 305', 25), ('KT. 306', 25), ('KT. 307', 25), ('KT. 308', 25),
('KT. 401', 25), ('KT. 402', 25), ('KT. 403', 25), ('KT. 404', 25),
('KT. 405', 25), ('KT. 406', 25), ('KT. 407', 25), ('KT. 408', 25),
('KT. 501', 25), ('KT. 502', 25), ('KT. 503', 25), ('KT. 504', 25),
('KT. 505', 25), ('KT. 506', 25), ('KT. 507', 25), ('KT. 508', 25);

GO

CREATE TABLE Tbl_exam_shift(
	exam_shift_id INT IDENTITY(1,1) PRIMARY KEY,
	shift_name VARCHAR(4),
	start_time TIME
);

GO

INSERT INTO Tbl_exam_shift (shift_name, start_time) VALUES
('Ca 1', '07:00'),
('Ca 2', '08:30'),
('Ca 3', '10:00'),
('Ca 4', '11:30'),
('Ca 5', '13:00'),
('Ca 6', '14:30'),
('Ca 7', '16:00'),
('Ca 8', '17:30');

GO

CREATE TABLE Tbl_students (
    student_id INT IDENTITY(1,1) PRIMARY KEY,
	student_code VARCHAR(20) NOT NULL,
	student_identifier VARCHAR(20) NOT NULL,
    full_name NVARCHAR(100) NOT NULL,
	class_id INT FOREIGN KEY REFERENCES Tbl_class(class_id),
    date_of_birth DATE,
    gender INT,
    email VARCHAR(100),
    phone VARCHAR(15),
	face_encoding VARBINARY(MAX) NULL,
	image_path VARCHAR(500)
);

GO

CREATE TABLE Tbl_register_study(
	register_id INT IDENTITY(1,1) PRIMARY KEY,
	student_id INT FOREIGN KEY REFERENCES Tbl_students(student_id),
	course_id INT FOREIGN KEY REFERENCES Tbl_courses(course_id),
	register_day DATE,
	process_score FLOAT,
	final_score FLOAT,
	total_score AS (COALESCE(process_score, 0) + COALESCE(final_score, 0)) / 2 PERSISTED
);

GO

CREATE TABLE Tbl_exam_management(
	exam_id INT IDENTITY(1,1) PRIMARY KEY,
	exam_name NVARCHAR(200) NOT NULL,
	date_start DATE
);

GO

CREATE TABLE Tbl_exam_schedule(
	exam_schedule_id INT IDENTITY(1,1) PRIMARY KEY,
	exam_id INT FOREIGN KEY REFERENCES Tbl_exam_management(exam_id),
	room_id INT FOREIGN KEY REFERENCES Tbl_rooms(room_id),
	exam_day DATE,
	exam_shift_id INT FOREIGN KEY REFERENCES Tbl_exam_shift(exam_shift_id),
	register_id INT FOREIGN KEY REFERENCES Tbl_register_study(register_id),
	status BIT DEFAULT 0
);

GO




