import os
import time
import requests
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC


def download_google_images(query, num_images=100, output_dir="downloads"):
    save_dir = os.path.join(output_dir, query.replace(" ", "_"))
    os.makedirs(save_dir, exist_ok=True)

    # --- Setup Chrome ---
    chrome_options = Options()
    chrome_options.add_argument("--start-maximized")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--log-level=3")
    chrome_options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/121.0.0.0 Safari/537.36"
    )
    driver = webdriver.Chrome(options=chrome_options)

    search_url = f"https://www.google.com/search?q={query}&tbm=isch"
    print(f"[*] Opening Google Images: {search_url}")
    driver.get(search_url)
    time.sleep(2)

    image_urls = set()
    scrolls = 0

    while len(image_urls) < num_images and scrolls < 50:
        scrolls += 1
        print(f"[*] Scroll attempt {scrolls}")
        driver.find_element(By.TAG_NAME, "body").send_keys(Keys.END)
        time.sleep(2)

        thumbnails = driver.find_elements(By.CSS_SELECTOR, "img.YQ4gaf")
        print(f"[*] Found {len(thumbnails)} thumbnails so far...")

        for idx in range(len(thumbnails)):
            if len(image_urls) >= num_images:
                break

            try:
                # locate fresh each time (avoid stale element)
                thumb_xpath = f"(//img[@class='YQ4gaf'])[{idx+1}]"
                try:
                    thumb = WebDriverWait(driver, 2).until(
                        EC.presence_of_element_located((By.XPATH, thumb_xpath))
                    )
                except:
                    continue

                src = thumb.get_attribute("src")
                if not src or src.startswith("data:image"):
                    continue

                ActionChains(driver).move_to_element(thumb).perform()

                # safe click with retry
                clicked = False
                for attempt in range(2):
                    try:
                        WebDriverWait(driver, 2).until(
                            EC.element_to_be_clickable((By.XPATH, thumb_xpath))
                        ).click()
                        clicked = True
                        break
                    except Exception:
                        try:
                            thumb = driver.find_element(By.XPATH, thumb_xpath)
                            driver.execute_script("arguments[0].click();", thumb)
                            clicked = True
                            break
                        except:
                            time.sleep(1)

                if not clicked:
                    continue

                time.sleep(1)

                # collect larger preview images
                candidates = driver.find_elements(By.CSS_SELECTOR, "img.iPVvYb, img.sFlh5c.FyHeAf, img.n3VNCb")
                for img in candidates:
                    big_src = img.get_attribute("src")
                    if big_src and big_src.startswith("http") and "gstatic.com" not in big_src:
                        if big_src not in image_urls:
                            image_urls.add(big_src)
                            print(f"[+] Collected {len(image_urls)}")
                            break

            except Exception as e:
                print(f"[-] Could not process thumbnail {idx}: {e}")
                continue

    driver.quit()
    print(f"\n[+] Total unique images collected: {len(image_urls)}")
    print("[*] Starting download...")

    for idx, url in enumerate(list(image_urls)[:num_images]):
        try:
            img_data = requests.get(url, timeout=10).content
            file_path = os.path.join(save_dir, f"{query.replace(' ', '_')}_{idx+1}.jpg")
            with open(file_path, "wb") as f:
                f.write(img_data)
            print(f"[+] Saved {file_path}")
        except Exception as e:
            print(f"[-] Failed to download {url}: {e}")

    print(f"\n[+] Done! Images saved in {save_dir}")


if __name__ == "__main__":
    search_query = input("Enter search query: ")
    download_google_images(search_query, num_images=100)
