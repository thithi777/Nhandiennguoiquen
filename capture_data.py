import cv2
import os

def main():
    # 1. Tạo thư mục 'data' nếu chưa có
    save_dir = "data"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 2. Mở Webcam
    cap = cv2.VideoCapture(0)
    print("=== HƯỚNG DẪN THU THẬP DỮ LIỆU ===")
    print(" - Nhìn thẳng vào camera.")
    print(" - Bấm phím 'c' để chụp ảnh.")
    print(" - Bấm phím 'q' để thoát.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        cv2.imshow("Thu Thap Du Lieu Khuon Mat", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            # Khi bấm 'c', yêu cầu nhập tên vào cửa sổ dòng lệnh (terminal)
            name = input("=> Nhập tên người này (viết liền không dấu, VD: Nam): ")
            if name.strip() != "":
                # Lưu ảnh với tên file là tên người
                file_path = os.path.join(save_dir, f"{name}.jpg")
                cv2.imwrite(file_path, frame)
                print(f"[THÀNH CÔNG] Đã lưu ảnh vào: {file_path}")
            else:
                print("[LỖI] Tên không hợp lệ, chưa lưu ảnh.")
                
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()