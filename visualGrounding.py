import os
import time
import logging
import requests
import pyautogui
import pygetwindow as gw
import easyocr
import numpy as np
from PIL import ImageGrab
import cv2
import anthropic
from google import genai
import base64
import re


# ==========================================
# Configuration and Setup
# ==========================================

# Set up standard logging to track the grounding coordinates
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)

os.environ["GOOGLE_API_KEY"] = "YOUR API KEY"
# os.environ["GROUNDING_BACKEND"] = "gemini"   # switch to Gemini (free tier)
# os.environ["GROUNDING_BACKEND"] = "vlm"   # switch to Anthropic Claude (paid)
os.environ["GROUNDING_BACKEND"] = "ocr"   # switch to EasyOCR

TARGET_DIR = os.path.normpath(os.path.expanduser("~/Desktop/tjm-project"))
os.makedirs(TARGET_DIR, exist_ok=True)
TARGET_Screenshots=os.path.join(TARGET_DIR, "screenshots")
os.makedirs(TARGET_Screenshots, exist_ok=True)

# Initialize EasyOCR reader (Downloads model on first run)
logging.info("Initializing EasyOCR reader. (May download model on first run)...")
# We only need English for "Notepad"
reader = easyocr.Reader(['en'], gpu=False)

# ==========================================
# Detection Logic (Interview Discussion Prep)
# ==========================================
def ground_notepad_icon() -> tuple[int, int]:
    """
    Semantically locates the "Notepad" icon on the screen using OCR.
    
    INTERVIEW DISCUSSION POINTS:
    1. Why not cv2.matchTemplate?
       - Template matching is brittle. It looks for exact pixel matrices. If the user
         changes to Dark Mode, changes monitor scaling (e.g., 4K vs 1080p), or changes 
         icon sizes, template matching fails silently or requires multiple templates.
       - Semantic Grounding (like the MLLM/OCR approach here) looks for the *meaning* 
         (the text "Notepad"). This inherently provides Scale & Theme Invariance.
         
    2. Inference Time:
       - EasyOCR (CPU): Takes ~0.5s to 2s per frame depending on the processor.
       - Compared to a local VLM (like LLaVA or a grounded model from ScreenSpot-Pro), 
         OCR + heuristics is significantly faster for pure text-based UI grounding,
         whereas a VLM might take 5-10 seconds on CPU.
         
    3. Scaling to 4K / Mac:
       - This approach naturally scales to 4K because text remains readable text.
       - On macOS, the application launcher is different (Spotlight/Launchpad), but if
         we were finding a desktop folder, the text-centric OCR approach would still 
         find it without needing new pixel templates.
         
    4. Ambiguity Resolution:
       - By enforcing `text.strip().lower() == "notepad"`, we naturally ignore 
         "Notepad++", which a naive fuzzy-match or VLM might confuse.
    
    5. Failure Mode:
       - It fails "loudly". If it can't find exact text, it returns None, prompting a retry.
       - Template matching might fail "silently" by clicking a false positive with the 
         highest (but still low) confidence score.
    """
    screenshot = ImageGrab.grab()
    # Convert PIL image to numpy array for OpenCV/EasyOCR
    img_np = np.array(screenshot)
    
    # Read text from the screenshot
    results = reader.readtext(img_np)
    
    for (bbox, text, prob) in results:
        # Ambiguity Resolution: Exact match ensures we don't click "Notepad++"
        if text.strip().lower() == "notepad":
            # bbox is formatted as: [[x1,y1], [x2,y1], [x2,y2], [x1,y2]]
            x_coords = [point[0] for point in bbox]
            y_coords = [point[1] for point in bbox]
            
            # Center of the text box
            center_x = int(sum(x_coords) / 4)
            center_y = int(sum(y_coords) / 4)
            
            # Grounding logic: Desktop icons typically have the icon directly above the text.
            # We apply a slight negative Y offset to click the center of the visual icon itself.
            # Even if we click the text, Windows handles double-clicks on icon labels, 
            # but aiming for the icon is safer.
            icon_center_y = center_y - 30 
            
            logging.info(f"Grounding successful! Found 'Notepad' at text center ({center_x}, {center_y}). Target click: ({center_x}, {icon_center_y})")
            return center_x, icon_center_y
            
    logging.warning("Grounding failed. 'Notepad' text not found in current screen state.")
    return None, None

def ground_icon_vlm(target_description: str, screenshot_path: str) -> tuple[int, int]:
    """
    MLLM-based visual grounding using a vision-capable API.

    Implements the MLLM grounding paradigm described in the ScreenSpot-Pro paper
    (arxiv 2504.07981), where a multimodal large language model is prompted with
    a screenshot and a natural language target description, and asked to return
    the center (x, y) pixel coordinates of the target UI element.

    The backend can be switched via the GROUNDING_BACKEND environment variable:
      - "gemini" (default): Uses Google Gemini 2.0 Flash (free tier) via google-genai SDK.
      - "vlm": Uses Claude claude-sonnet-4-20250514 via the Anthropic SDK (paid, requires ANTHROPIC_API_KEY).
      - "ocr": Falls back to ground_notepad_icon() (EasyOCR-based).

    Args:
        target_description: Natural language description of the target element,
                            e.g. "Notepad desktop icon".
        screenshot_path:    Absolute path to a saved screenshot file (PNG/JPG).

    Returns:
        A (x, y) tuple of integer pixel coordinates representing the center of
        the grounded element, or (None, None) on failure.
    """
    backend = os.environ.get("GROUNDING_BACKEND", "gemini").lower()

    if backend == "ocr":
        logging.info("GROUNDING_BACKEND=ocr — delegating to ground_notepad_icon().")
        return ground_notepad_icon()

    if backend == "gemini":
        

        # --- Google Gemini path (free tier) ---
        try:
            client = genai.Client()  # Reads GEMINI_API_KEY or GOOGLE_API_KEY from env

            prompt = (
                f"You are a precise UI element locator. "
                f"Given the screenshot, find the UI element described as: '{target_description}'. "
                f"Respond with ONLY a JSON object in the format: {{\"x\": <int>, \"y\": <int>}} "
                f"where x and y are the pixel coordinates of the center of the element. "
                f"Do not include any other text."
            )

            image_file = genai.types.Part.from_uri(
                file_uri=screenshot_path,
                mime_type=None
            )
            # Upload the file first, then reference it
            uploaded_file = client.files.upload(file=screenshot_path)

            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=[uploaded_file, prompt],
            )

            response_text = response.text.strip()
            logging.info(f"Gemini grounding raw response: {response_text}")

            # Parse JSON coordinates from response
            match = re.search(r'\{[^}]*"x"\s*:\s*(\d+)[^}]*"y"\s*:\s*(\d+)[^}]*\}', response_text)
            if match:
                x, y = int(match.group(1)), int(match.group(2))
                annotate_and_save_screenshot((x, y), target_description, screenshot_path)
                logging.info(f"Gemini grounding successful: ({x}, {y}) for '{target_description}'.")
                return x, y
            else:
                logging.warning(f"Gemini grounding: could not parse coordinates from response: {response_text}")
                return None, None

        except Exception as e:
            logging.warning(f"Gemini grounding failed with exception: {e}")
            return None, None

    # --- Anthropic VLM path ---
    try:
        with open(screenshot_path, "rb") as f:
            image_data = base64.standard_b64encode(f.read()).decode("utf-8")

        # Detect media type from file extension
        ext = os.path.splitext(screenshot_path)[1].lower()
        media_type_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
        media_type = media_type_map.get(ext, "image/png")

        prompt = (
            f"You are a precise UI element locator. "
            f"Given the screenshot, find the UI element described as: '{target_description}'. "
            f"Respond with ONLY a JSON object in the format: {{\"x\": <int>, \"y\": <int>}} "
            f"where x and y are the pixel coordinates of the center of the element. "
            f"Do not include any other text."
        )

        client = anthropic.Anthropic()  # Reads ANTHROPIC_API_KEY from env
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=64,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_data,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )

        response_text = message.content[0].text.strip()
        logging.info(f"VLM grounding raw response: {response_text}")

        # Parse JSON coordinates from response
        match = re.search(r'\{[^}]*"x"\s*:\s*(\d+)[^}]*"y"\s*:\s*(\d+)[^}]*\}', response_text)
        if match:
            x, y = int(match.group(1)), int(match.group(2))
            annotate_and_save_screenshot((x, y), target_description, screenshot_path)
            logging.info(f"VLM grounding successful: ({x}, {y}) for '{target_description}'.")
            return x, y
        else:
            logging.warning(f"VLM grounding: could not parse coordinates from response: {response_text}")
            return None, None

    except Exception as e:
        logging.warning(f"VLM grounding failed with exception: {e}")
        return None, None


def annotate_and_save_screenshot(coords: tuple[int, int], label: str, output_path: str) -> None:
    """
    Captures a fresh screenshot, annotates it with a red circle and text label
    at the given (x, y) coordinates using OpenCV, and saves it to output_path.

    This utility is intended for debugging and visual verification. It does NOT
    affect the main automation loop unless explicitly called.

    Args:
        coords:      A (x, y) tuple of pixel coordinates to annotate.
        label:       A text label drawn near the annotation point.
        output_path: Absolute path where the annotated image will be saved (PNG).
    """
    x, y = coords
    screenshot = ImageGrab.grab()
    img_np = np.array(screenshot)
    # PIL gives RGB; OpenCV expects BGR
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # Draw a red circle at the target coordinates
    cv2.circle(img_bgr, (x, y), radius=20, color=(0, 0, 255), thickness=3)

    # Draw a filled rectangle behind the label for readability
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    cv2.rectangle(
        img_bgr,
        (x + 5, y - text_h - 10),
        (x + 5 + text_w, y + baseline - 10),
        (0, 0, 0),
        cv2.FILLED,
    )
    cv2.putText(img_bgr, label, (x + 5, y - 5), font, font_scale, (0, 0, 255), thickness)

    cv2.imwrite(output_path, img_bgr)
    logging.info(f"Annotated screenshot saved to: {output_path}")


def handle_existing_file_in_dialog() -> None:
    """
    Handles the 'Confirm Save As' / 'Replace?' overwrite dialog that may appear
    after pressing Enter in the Save As dialog when a file already exists.

    Polls active window titles for up to 2 seconds looking for keywords
    'confirm' or 'replace'. If such a dialog is detected, presses Enter once
    to confirm the overwrite. Logs whether an overwrite dialog was handled.

    This helper is called inside main() immediately after the Save As Enter
    keypress (Step 5) without removing the original press('enter') line.
    """
    deadline = time.time() + 2.0
    overwrite_handled = False
    while time.time() < deadline:
        titles = gw.getAllTitles()
        for title in titles:
            if title and any(kw in title.lower() for kw in ("confirm", "replace")):
                logging.info(f"Overwrite dialog detected (title: '{title}'). Pressing Enter to confirm.")
                pyautogui.press('enter')
                overwrite_handled = True
                break
        if overwrite_handled:
            break
        time.sleep(0.1)

    if not overwrite_handled:
        logging.info("No overwrite dialog detected within 2 seconds.")


def wait_for_window(title_substring: str, timeout: int = 5) -> bool:
    """
    Verification Loop: Polls active windows to ensure the click succeeded.
    """
    start_time = time.time()
    while time.time() - start_time < timeout:
        windows = gw.getAllTitles()
        if any(title_substring.lower() in win.lower() for win in windows if win):
            return True
        time.sleep(0.5)
    return False

# ==========================================
# Core Workflow
# ==========================================


url = "https://jsonplaceholder.typicode.com/posts"

def fetch_posts():

    
    try:
        logging.info("Fetching posts from API...")   
        response = requests.get(url, timeout=30) 
        logging.info(f'response status code: {response.status_code}')
        return response.json()[:10]  # First 10 posts
    except requests.RequestException as e:
        logging.error(f"API Unavailability handled gracefully: {e}")
        logging.info("Network error encountered. Returning fallback mock data to ensure the demo continues.")
        # Fallback to mock data so the visual grounding demo can still be shown in the interview
        return [
            {"id": 1, "title": "Fallback Post 1", "body": "This is fallback content because the API connection was reset."},
            {"id": 2, "title": "Fallback Post 2", "body": "This ensures the automation logic can still be demonstrated."},
            {
                "userId": 1,
                "id": 3,
                "title": "ea molestias quasi exercitationem repellat qui ipsa sit aut",
                "body": "et iusto sed quo iure\nvoluptatem occaecati omnis eligendi aut ad\nvoluptatem doloribus vel accusantium quis pariatur\nmolestiae porro eius odio et labore et velit aut"
            },
            {
                "userId": 1,
                "id": 4,
                "title": "eum et est occaecati",
                "body": "ullam et saepe reiciendis voluptatem adipisci\nsit amet autem assumenda provident rerum culpa\nquis hic commodi nesciunt rem tenetur doloremque ipsam iure\nquis sunt voluptatem rerum illo velit"
            },
            {
                "userId": 1,
                "id": 5,
                "title": "nesciunt quas odio",
                "body": "repudiandae veniam quaerat sunt sed\nalias aut fugiat sit autem sed est\nvoluptatem omnis possimus esse voluptatibus quis\nest aut tenetur dolor neque"
            },
            {
                "userId": 1,
                "id": 6,
                "title": "dolorem eum magni eos aperiam quia",
                "body": "ut aspernatur corporis harum nihil quis provident sequi\nmollitia nobis aliquid molestiae\nperspiciatis et ea nemo ab reprehenderit accusantium quas\nvoluptate dolores velit et doloremque molestiae"
            },
            {
                "userId": 1,
                "id": 7,
                "title": "magnam facilis autem",
                "body": "dolore placeat quibusdam ea quo vitae\nmagni quis enim qui quis quo nemo aut saepe\nquidem repellat excepturi ut quia\nsunt ut sequi eos ea sed quas"
            },
            {
                "userId": 1,
                "id": 8,
                "title": "dolorem dolore est ipsam",
                "body": "dignissimos aperiam dolorem qui eum\nfacilis quibusdam animi sint suscipit qui sint possimus cum\nquaerat magni maiores excepturi\nipsam ut commodi dolor voluptatum modi aut vitae"
            },
            {
                "userId": 1,
                "id": 9,
                "title": "nesciunt iure omnis dolorem tempora et accusantium",
                "body": "consectetur animi nesciunt iure dolore\nenim quia ad\nveniam autem ut quam aut nobis\net est aut quod aut provident voluptas autem voluptas"
            },
            {
                "userId": 1,
                "id": 10,
                "title": "optio molestias id quia eum",
                "body": "quo et expedita modi cum officia vel magni\ndoloribus qui repudiandae\nvero nisi sit\nquos veniam quod sed accusamus veritatis error"
            }
        ]

def main():
    logging.info("Starting Vision-Based Desktop Automation...")
    posts = fetch_posts()
    if not posts:
        logging.error("No posts to process. Exiting.")
        return
   
    for post in posts:
        logging.info(f"Processing Post ID: {post['id']}")
        
        # 1. Retry Mechanism for Grounding
        target_x, target_y = None, None
        for attempt in range(3):
            logging.info(f"Grounding attempt {attempt + 1}/3...")
            # Capture and save a screenshot for the VLM to analyze
            # screenshot = ImageGrab.grab()
            # screenshot_file = os.path.join(TARGET_Screenshots, f"grounding_attempt_{attempt + 1}.png")
            # screenshot.save(screenshot_file)
            x, y = ground_notepad_icon();  # ground_icon_vlm("Notepad desktop icon", screenshot_file)
            if x is not None and y is not None:
                target_x, target_y = x, y
                break
            time.sleep(1) # 1s delay as requested
            
        if target_x is None:
            logging.error(f"Graceful Failure: Could not locate Notepad after 3 attempts. Skipping Post {post['id']}.")
            continue
            
        # 2. Launch Application
        # Move slightly slower for visual debugging, then double click
        pyautogui.moveTo(target_x, target_y, duration=0.5)
        pyautogui.doubleClick()
        
        # 3. Verification Loop
        logging.info("Verifying application launch...")
        if not wait_for_window("Notepad"):
            logging.error("Verification Failed: Notepad window did not appear. Possible missed click.")
            continue
            
        logging.info("Window verified. Typing content...")
        
        # Bring window to front (fallback for some OS configs)
        notepad_windows = [w for w in gw.getWindowsWithTitle("Notepad") if w.title]
        if notepad_windows:
            try:
                notepad_windows[0].activate()
            except Exception as e:
                logging.debug(f"Activation note: {e}")
                
        time.sleep(0.5) # Buffer for UI responsiveness
        
        # 4. Type Content
        content = f"Title: {post['title']}\n\n{post['body']}"
        # PyAutoGUI write is safe but slow, we can increase interval if needed
        pyautogui.write(content, interval=0.02)
        
        # 5. Save File
        logging.info("Saving file...")
        pyautogui.hotkey('ctrl', 's')
        time.sleep(1) # Wait for Save As dialog
        
        # Type absolute path
        file_path = os.path.join(TARGET_DIR, f"post_{post['id']}.txt")
        pyautogui.write(file_path, interval=0.02)
        time.sleep(0.5)
        pyautogui.press('enter')
        # handle_existing_file_in_dialog()
        time.sleep(1) # Wait for disk write
        
        # 6. Close Notepad completely
        logging.info("Closing Notepad...")
        # Use hotkey to close, as it's active
        pyautogui.hotkey('alt', 'f4')
        time.sleep(0.5)
        
    logging.info("Automation completed successfully.")

if __name__ == "__main__":
    main()
