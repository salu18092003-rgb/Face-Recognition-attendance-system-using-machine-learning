import mysql.connector

def connect_db():

    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="your_password",
        database="face_attendance"
    )


def create_tables():

    con = connect_db()
    cursor = con.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students(
            student_id VARCHAR(30) PRIMARY KEY,
            name VARCHAR(100)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance(
            id INT AUTO_INCREMENT PRIMARY KEY,
            student_id VARCHAR(30),
            attendance_date DATE,
            attendance_time TIME,
            status VARCHAR(20),
            UNIQUE KEY unique_daily_attendance
            (student_id, attendance_date),
            FOREIGN KEY(student_id)
            REFERENCES students(student_id)
        )
    """)

    con.commit()
    con.close()


def register_student(student_id, name):

    con = connect_db()
    cursor = con.cursor()

    cursor.execute(
        "INSERT INTO students VALUES(%s,%s)",
        (student_id, name)
    )

    con.commit()
    con.close()


def mark_attendance(student_id):

    con = connect_db()
    cursor = con.cursor()

    cursor.execute("""
        INSERT IGNORE INTO attendance
        (student_id, attendance_date, attendance_time, status)
        VALUES(%s, CURDATE(), CURTIME(), 'Present')
    """, (student_id,))

    inserted = cursor.rowcount == 1

    con.commit()
    con.close()

    return inserted