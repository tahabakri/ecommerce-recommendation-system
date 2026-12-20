"""
Generate a simulated electronics store dataset for demonstration and testing.

Note: All products, prices (in GEL), and customer interactions created by this
script are synthetic data. They do not represent real customer records or
verified market prices.
"""

from datetime import datetime, timedelta
from pathlib import Path
import random
import numpy as np
import pandas as pd


RANDOM_SEED = 42


def create_products():
    """Return a DataFrame of 100 simulated electronics products and their tags."""
    # Each tuple: (name, category, brand, price_gel, description, interest_tags)
    catalog = [
        # --- Laptops (10) ---
        (
            "Lenovo ThinkPad E14 Business Laptop",
            "Laptops",
            "Lenovo",
            2490,
            "14-inch Full HD business laptop with Intel Core i5, 16GB RAM, 512GB NVMe SSD, quiet keyboard, and long battery life for office work.",
            ["office", "student"],
        ),
        (
            "Dell Latitude 5440 Office Laptop",
            "Laptops",
            "Dell",
            2790,
            "14-inch portable corporate laptop with Intel Core i5, 16GB RAM, 512GB SSD, USB-C docking support, and durable aluminum chassis for daily office productivity.",
            ["office"],
        ),
        (
            "HP ProBook 450 G10 Laptop",
            "Laptops",
            "HP",
            2350,
            "15.6-inch office laptop with Intel Core i5, 16GB DDR4 RAM, 512GB SSD, numeric keypad, and anti-glare IPS display for spreadsheets and meetings.",
            ["office", "student"],
        ),
        (
            "Apple MacBook Air 13 M3 Laptop",
            "Laptops",
            "Apple",
            3690,
            "Lightweight 13.6-inch Retina ultrabook with Apple M3 chip, 16GB unified memory, 512GB SSD, silent fanless design, and all-day battery for work and study.",
            ["mobile", "office", "creator", "student"],
        ),
        (
            "Apple MacBook Pro 14 M3 Pro Laptop",
            "Laptops",
            "Apple",
            5490,
            "High-performance 14-inch Liquid Retina XDR creator laptop with M3 Pro chip, 18GB memory, 1TB SSD for software development, video editing, and photo workflows.",
            ["creator", "mobile"],
        ),
        (
            "ASUS Zenbook 14 OLED Ultrabook",
            "Laptops",
            "ASUS",
            3150,
            "Slim 14-inch 2.8K OLED laptop with Intel Core Ultra 7, 16GB RAM, 1TB NVMe SSD, lightweight metal body for travel, coding, and creative design.",
            ["creator", "office"],
        ),
        (
            "Acer Aspire 5 Everyday Laptop",
            "Laptops",
            "Acer",
            1590,
            "Affordable 15.6-inch Full HD student laptop with AMD Ryzen 5, 16GB RAM, 512GB SSD, Wi-Fi 6, and comfortable keyboard for lectures and everyday browsing.",
            ["student", "casual"],
        ),
        (
            "Lenovo IdeaPad Slim 3 Student Laptop",
            "Laptops",
            "Lenovo",
            1450,
            "Budget-friendly 15.6-inch laptop with Intel Core i3, 8GB RAM, 512GB SSD, lightweight frame, and fast charging for university coursework and online classes.",
            ["student", "casual"],
        ),
        (
            "Dell XPS 15 Creator Laptop",
            "Laptops",
            "Dell",
            4890,
            "15.6-inch 3.5K OLED workstation laptop with Intel Core i7, 32GB DDR5 RAM, 1TB SSD, and RTX graphics for 3D design, coding, and video production.",
            ["creator"],
        ),
        (
            "HP Pavilion 14 Portable Laptop",
            "Laptops",
            "HP",
            1950,
            "Compact 14-inch everyday laptop with AMD Ryzen 5, 16GB RAM, 512GB SSD, dual speakers, and sleek silver finish for home and student tasks.",
            ["student", "office", "casual"],
        ),
        # --- Gaming Laptops (9) ---
        (
            "ASUS ROG Strix G16 Gaming Laptop",
            "Gaming Laptops",
            "ASUS",
            4590,
            "16-inch 165Hz gaming laptop with Intel Core i7, NVIDIA RTX 4060 GPU, 16GB DDR5 RAM, 1TB NVMe SSD, and RGB backlit keyboard for modern AAA gaming.",
            ["gaming_laptop", "pc_gamer"],
        ),
        (
            "ASUS TUF Gaming A15 Laptop",
            "Gaming Laptops",
            "ASUS",
            3290,
            "Durable 15.6-inch 144Hz gaming laptop with AMD Ryzen 7, NVIDIA RTX 4050 GPU, 16GB DDR5 RAM, 512GB SSD, and dual-fan cooling for smooth esports gameplay.",
            ["gaming_laptop"],
        ),
        (
            "Lenovo Legion Slim 5 Gaming Laptop",
            "Gaming Laptops",
            "Lenovo",
            4350,
            "16-inch QHD 165Hz gaming laptop with AMD Ryzen 7, NVIDIA RTX 4060, 16GB DDR5 RAM, 1TB SSD, and clean thermal design for gaming and content creation.",
            ["gaming_laptop", "creator"],
        ),
        (
            "Lenovo LOQ 15 Gaming Laptop",
            "Gaming Laptops",
            "Lenovo",
            2890,
            "Entry-level 15.6-inch 144Hz gaming laptop with Intel Core i5, NVIDIA RTX 4050, 16GB RAM, 512GB NVMe SSD for competitive gaming and university projects.",
            ["gaming_laptop", "student"],
        ),
        (
            "MSI Katana 15 Gaming Laptop",
            "Gaming Laptops",
            "MSI",
            3590,
            "15.6-inch 144Hz IPS gaming laptop with Intel Core i7, NVIDIA RTX 4060, 16GB DDR5 RAM, 1TB SSD, and 4-zone RGB keyboard built for high frame rates.",
            ["gaming_laptop"],
        ),
        (
            "MSI Raider GE68 High-End Gaming Laptop",
            "Gaming Laptops",
            "MSI",
            6190,
            "Flagship 16-inch 240Hz QHD gaming laptop with Intel Core i9, NVIDIA RTX 4080, 32GB DDR5 RAM, 2TB NVMe SSD, and advanced cooler boost system.",
            ["gaming_laptop", "pc_gamer"],
        ),
        (
            "Acer Predator Helios Neo 16 Gaming Laptop",
            "Gaming Laptops",
            "Acer",
            4190,
            "16-inch 165Hz WUXGA gaming laptop with Intel Core i7, NVIDIA RTX 4060, 16GB DDR5 RAM, 1TB SSD, and liquid metal cooling for heavy gaming sessions.",
            ["gaming_laptop"],
        ),
        (
            "HP Victus 16 Gaming Laptop",
            "Gaming Laptops",
            "HP",
            2990,
            "16.1-inch 144Hz gaming laptop with AMD Ryzen 5, NVIDIA RTX 4050, 16GB RAM, 512GB SSD, and understated design suitable for gaming and study.",
            ["gaming_laptop", "student"],
        ),
        (
            "Acer Nitro V 15 Gaming Laptop",
            "Gaming Laptops",
            "Acer",
            2650,
            "Budget 15.6-inch 144Hz gaming laptop with Intel Core i5, NVIDIA RTX 3050, 16GB RAM, 512GB NVMe SSD for esports titles and everyday multitasking.",
            ["gaming_laptop", "casual"],
        ),
        # --- Smartphones (9) ---
        (
            "Apple iPhone 15 128GB Smartphone",
            "Smartphones",
            "Apple",
            2490,
            "6.1-inch Super Retina OLED smartphone with A16 chip, 48MP dual camera, USB-C charging, ceramic shield, and smooth iOS ecosystem integration.",
            ["mobile", "casual"],
        ),
        (
            "Apple iPhone 15 Pro 256GB Smartphone",
            "Smartphones",
            "Apple",
            3490,
            "6.1-inch 120Hz ProMotion titanium smartphone with A17 Pro chip, triple pro camera system, USB-C, and high-speed video capture for creators.",
            ["mobile", "creator"],
        ),
        (
            "Samsung Galaxy S24 256GB Smartphone",
            "Smartphones",
            "Samsung",
            2390,
            "6.2-inch 120Hz AMOLED flagship Android smartphone with triple camera, IP68 water resistance, fast wireless charging, and bright outdoor display.",
            ["mobile", "office"],
        ),
        (
            "Samsung Galaxy S24 Ultra 256GB Smartphone",
            "Smartphones",
            "Samsung",
            3590,
            "6.8-inch QHD AMOLED smartphone with built-in S Pen stylus, 200MP zoom camera, titanium frame, and long battery life for mobile productivity.",
            ["mobile", "office", "creator"],
        ),
        (
            "Samsung Galaxy A55 5G Smartphone",
            "Smartphones",
            "Samsung",
            1190,
            "Mid-range 6.6-inch 120Hz Super AMOLED 5G smartphone with 128GB storage, 50MP OIS camera, 5000mAh battery, and metal frame for daily use.",
            ["student", "mobile", "casual"],
        ),
        (
            "Xiaomi 14 256GB Smartphone",
            "Smartphones",
            "Xiaomi",
            2190,
            "Compact 6.36-inch 120Hz OLED flagship smartphone with Snapdragon processor, triple 50MP optics, and 90W hyper fast charging.",
            ["mobile"],
        ),
        (
            "Xiaomi Redmi Note 13 Pro Smartphone",
            "Smartphones",
            "Xiaomi",
            890,
            "Affordable 6.67-inch 120Hz AMOLED smartphone with 200MP camera, 256GB storage, 5100mAh battery, and 67W charger for students and everyday users.",
            ["student", "casual"],
        ),
        (
            "Google Pixel 8 128GB Smartphone",
            "Smartphones",
            "Google",
            1990,
            "6.2-inch 120Hz OLED Android smartphone with Tensor chip, clean software, sharp computational photography, and long-term security updates.",
            ["mobile", "student"],
        ),
        (
            "OnePlus 12R 256GB Smartphone",
            "Smartphones",
            "OnePlus",
            1790,
            "Fast 6.78-inch 120Hz AMOLED smartphone with Snapdragon chip, 16GB RAM, 5500mAh battery, and 100W rapid charging for mobile gaming and multitasking.",
            ["mobile", "gaming_laptop"],
        ),
        # --- Monitors (9) ---
        (
            "LG UltraGear 27 165Hz Gaming Monitor",
            "Monitors",
            "LG",
            890,
            "27-inch QHD IPS gaming monitor with 165Hz refresh rate, 1ms response time, G-Sync compatibility, and height-adjustable stand for smooth gameplay.",
            ["pc_gamer", "gaming_laptop"],
        ),
        (
            "ASUS TUF Gaming VG249Q 144Hz Monitor",
            "Monitors",
            "ASUS",
            540,
            "24-inch Full HD IPS esports gaming monitor with 144Hz refresh rate, 1ms MPRT, FreeSync Premium, and ergonomic tilt and swivel stand.",
            ["pc_gamer", "gaming_laptop"],
        ),
        (
            "MSI MAG 274QRF 180Hz Gaming Monitor",
            "Monitors",
            "MSI",
            1050,
            "27-inch Rapid IPS QHD gaming monitor with 180Hz refresh rate, 1ms GTG, vivid color gamut, and low blue light mode for long desktop gaming sessions.",
            ["pc_gamer"],
        ),
        (
            "Samsung Odyssey G7 240Hz Curved Monitor",
            "Monitors",
            "Samsung",
            1690,
            "27-inch 1000R curved QHD gaming monitor with 240Hz refresh rate, HDR600, 1ms response time, and RGB rear lighting for competitive PC gamers.",
            ["pc_gamer"],
        ),
        (
            "Dell UltraSharp U2723QE 4K USB-C Monitor",
            "Monitors",
            "Dell",
            1950,
            "27-inch 4K UHD IPS Black professional monitor with 90W USB-C power delivery, built-in USB hub, and factory color calibration for office and creators.",
            ["office", "creator"],
        ),
        (
            "LG 27UP850N 4K IPS Creator Monitor",
            "Monitors",
            "LG",
            1390,
            "27-inch 4K UHD IPS monitor with 95% DCI-P3 color accuracy, USB-C 96W charging, HDR400, and ergonomic stand for design, coding, and editing.",
            ["creator", "office"],
        ),
        (
            "Dell P2423D 24-inch Office Monitor",
            "Monitors",
            "Dell",
            690,
            "24-inch QHD IPS business monitor with comfort-view low blue light screen, DisplayPort, HDMI, and height-adjustable stand for office desks.",
            ["office"],
        ),
        (
            "BenQ GW2785TC 27-inch Coding Monitor",
            "Monitors",
            "BenQ",
            760,
            "27-inch Full HD IPS eye-care monitor with USB-C 60W charging, coding color mode, noise-cancellation microphone, and daisy-chain support.",
            ["office", "creator", "student"],
        ),
        (
            "Samsung ViewFinity S6 32-inch QHD Monitor",
            "Monitors",
            "Samsung",
            1150,
            "32-inch QHD IPS productivity monitor with USB-C hub, Ethernet port, HDR10, and split-screen multitasking support for developers and office work.",
            ["office", "creator"],
        ),
        # --- Keyboards (7) ---
        (
            "Logitech G Pro X Mechanical Gaming Keyboard",
            "Keyboards",
            "Logitech",
            390,
            "Compact tenkeyless RGB mechanical gaming keyboard with hot-swappable tactile switches, detachable cable, and fast response for esports players.",
            ["pc_gamer", "gaming_laptop"],
        ),
        (
            "Razer BlackWidow V4 Mechanical Gaming Keyboard",
            "Keyboards",
            "Razer",
            480,
            "Full-size mechanical RGB gaming keyboard with tactile green switches, macro keys, media roller, and magnetic wrist rest for desktop gaming setups.",
            ["pc_gamer"],
        ),
        (
            "HyperX Alloy Origins Core Gaming Keyboard",
            "Keyboards",
            "HyperX",
            310,
            "Compact aluminum tenkeyless mechanical gaming keyboard with linear red switches, customizable RGB lighting, and durable travel-friendly build.",
            ["pc_gamer", "gaming_laptop"],
        ),
        (
            "Keychron K2 Wireless Mechanical Keyboard",
            "Keyboards",
            "Keychron",
            290,
            "75% Bluetooth and wired mechanical keyboard with tactile brown switches, Mac and Windows layout, and white backlight for coding and typing.",
            ["creator", "office", "student"],
        ),
        (
            "Logitech MX Keys S Wireless Office Keyboard",
            "Keyboards",
            "Logitech",
            350,
            "Low-profile wireless backlit office keyboard with quiet spherically-dished keys, multi-device Bluetooth switching, and USB-C rechargeable battery.",
            ["office", "creator"],
        ),
        (
            "Logitech K380s Multi-Device Bluetooth Keyboard",
            "Keyboards",
            "Logitech",
            125,
            "Slim portable Bluetooth keyboard with silent scissor keys and three-device pairing for laptops, tablets, and students working anywhere.",
            ["student", "office", "mobile", "casual"],
        ),
        (
            "Dell KB700 Multi-Device Wireless Keyboard",
            "Keyboards",
            "Dell",
            180,
            "Full-size wireless business keyboard with quiet low-profile keys, numeric keypad, programmable shortcuts, and long battery life for office desks.",
            ["office"],
        ),
        # --- Computer Mice (7) ---
        (
            "Logitech G Pro X Superlight 2 Gaming Mouse",
            "Computer Mice",
            "Logitech",
            390,
            "Ultra-lightweight 60g wireless esports gaming mouse with high-precision optical sensor, low-latency receiver, and long rechargeable battery.",
            ["pc_gamer", "gaming_laptop"],
        ),
        (
            "Razer DeathAdder V3 Pro Gaming Mouse",
            "Computer Mice",
            "Razer",
            370,
            "Ergonomic lightweight wireless gaming mouse with 30K optical sensor, optical switches, and smooth PTFE feet designed for competitive FPS gaming.",
            ["pc_gamer", "gaming_laptop"],
        ),
        (
            "Logitech G305 Lightspeed Wireless Gaming Mouse",
            "Computer Mice",
            "Logitech",
            145,
            "Affordable wireless gaming mouse with HERO 12K sensor, 1ms report rate, 6 programmable buttons, and long AA battery life for laptop and desktop gaming.",
            ["gaming_laptop", "pc_gamer", "student"],
        ),
        (
            "HyperX Pulsefire Haste 2 Gaming Mouse",
            "Computer Mice",
            "HyperX",
            175,
            "Lightweight 53g wired gaming mouse with 26K sensor, flexible paracord cable, and crisp tactile clicks for fast gaming movements.",
            ["pc_gamer", "gaming_laptop"],
        ),
        (
            "Logitech MX Master 3S Wireless Office Mouse",
            "Computer Mice",
            "Logitech",
            320,
            "Ergonomic wireless productivity mouse with ultra-quiet clicks, electromagnetic scroll wheel, 8K DPI sensor, and multi-device flow for office and creators.",
            ["office", "creator"],
        ),
        (
            "Logitech MX Anywhere 3S Compact Mouse",
            "Computer Mice",
            "Logitech",
            245,
            "Portable Bluetooth travel mouse that tracks on glass, features quiet clicks, fast scrolling, and USB-C charging for mobile professionals and students.",
            ["office", "student", "mobile"],
        ),
        (
            "Dell MS3320W Wireless Office Mouse",
            "Computer Mice",
            "Dell",
            75,
            "Simple dual-mode Bluetooth and 2.4GHz wireless office mouse with comfortable ambidextrous shape and reliable battery life for everyday work.",
            ["office", "student", "casual"],
        ),
        # --- Headphones (8) ---
        (
            "HyperX Cloud III Gaming Headset",
            "Headphones",
            "HyperX",
            310,
            "Comfortable over-ear wired gaming headset with memory foam ear cushions, 53mm angled drivers, DTS spatial audio, and clear detachable microphone.",
            ["pc_gamer", "gaming_laptop"],
        ),
        (
            "Logitech G Pro X 2 Lightspeed Gaming Headset",
            "Headphones",
            "Logitech",
            690,
            "Wireless esports gaming headset with 50mm graphene drivers, low-latency wireless and Bluetooth connectivity, and detachable boom microphone.",
            ["pc_gamer", "gaming_laptop"],
        ),
        (
            "SteelSeries Arctis Nova 7 Wireless Gaming Headset",
            "Headphones",
            "SteelSeries",
            560,
            "Multi-platform wireless gaming headset with simultaneous 2.4GHz and Bluetooth audio, retractable noise-canceling mic, and 38-hour battery life.",
            ["gaming_laptop", "pc_gamer"],
        ),
        (
            "Sony WH-1000XM5 Noise Canceling Headphones",
            "Headphones",
            "Sony",
            950,
            "Premium wireless over-ear headphones with industry-leading active noise cancellation, 30-hour battery, clear call microphones, and travel case for office and flights.",
            ["office", "creator", "mobile"],
        ),
        (
            "Apple AirPods Pro 2 USB-C Earbuds",
            "Headphones",
            "Apple",
            790,
            "Compact wireless in-ear earbuds with active noise cancellation, adaptive transparency, spatial audio, and MagSafe USB-C charging case for smartphones.",
            ["mobile", "student", "casual"],
        ),
        (
            "Samsung Galaxy Buds2 Pro Wireless Earbuds",
            "Headphones",
            "Samsung",
            490,
            "Lightweight Bluetooth earbuds with 24-bit Hi-Fi audio, intelligent active noise canceling, IPX7 water resistance, and seamless Android pairing.",
            ["mobile", "student", "casual"],
        ),
        (
            "Audio-Technica ATH-M50x Studio Headphones",
            "Headphones",
            "Audio-Technica",
            460,
            "Closed-back wired studio monitoring headphones with accurate 45mm drivers, swiveling earcups, and rich detail for audio editing and content creation.",
            ["creator"],
        ),
        (
            "JBL Tune 770NC Wireless Headphones",
            "Headphones",
            "JBL",
            260,
            "Affordable foldable Bluetooth over-ear headphones with adaptive noise cancelling, multi-point connection, and up to 70 hours of battery life for students.",
            ["student", "casual", "mobile"],
        ),
        # --- Processors (7) ---
        (
            "AMD Ryzen 7 7800X3D Desktop Processor",
            "Processors",
            "AMD",
            1390,
            "8-core 16-thread AM5 desktop gaming processor with 3D V-Cache technology and high efficiency designed for maximum frame rates in PC games.",
            ["pc_gamer"],
        ),
        (
            "AMD Ryzen 5 7600X Desktop Processor",
            "Processors",
            "AMD",
            740,
            "6-core 12-thread AM5 desktop CPU with 5.3GHz boost clock and DDR5 support, offering strong value for mid-range gaming PC builds.",
            ["pc_gamer"],
        ),
        (
            "AMD Ryzen 9 7950X Workstation Processor",
            "Processors",
            "AMD",
            1990,
            "16-core 32-thread high-end desktop CPU with 5.7GHz boost clock for heavy 3D rendering, compiling code, video editing, and demanding multitasking.",
            ["creator", "pc_gamer"],
        ),
        (
            "Intel Core i5-14600K Desktop Processor",
            "Processors",
            "Intel",
            980,
            "14-core hybrid desktop processor with 5.3GHz turbo speed, unlocked multiplier, and balanced performance for PC gaming and creative applications.",
            ["pc_gamer", "creator"],
        ),
        (
            "Intel Core i7-14700K Desktop Processor",
            "Processors",
            "Intel",
            1350,
            "20-core desktop processor built for high-FPS PC gaming, streaming, video production, and multi-threaded software development.",
            ["pc_gamer", "creator"],
        ),
        (
            "Intel Core i9-14900K Flagship Processor",
            "Processors",
            "Intel",
            1950,
            "24-core flagship desktop CPU up to 6.0GHz designed for enthusiast gaming rigs and intensive workstation workloads.",
            ["pc_gamer", "creator"],
        ),
        (
            "AMD Ryzen 5 5600 Budget Desktop Processor",
            "Processors",
            "AMD",
            490,
            "6-core 12-thread AM4 desktop CPU with included stock cooler, ideal for affordable gaming computers and home office desktop upgrades.",
            ["pc_gamer", "casual"],
        ),
        # --- Graphics Cards (7) ---
        (
            "NVIDIA GeForce RTX 4060 8GB Graphics Card",
            "Graphics Cards",
            "MSI",
            1090,
            "Mid-range 8GB GDDR6 desktop GPU with DLSS 3 frame generation, ray tracing, and low power draw for smooth 1080p PC gaming.",
            ["pc_gamer"],
        ),
        (
            "ASUS Dual RTX 4060 Ti 16GB Graphics Card",
            "Graphics Cards",
            "ASUS",
            1590,
            "Dual-fan 16GB GDDR6 graphics card with DLSS 3 and large VRAM capacity suitable for 1440p gaming, AI experiments, and 3D rendering.",
            ["pc_gamer", "creator"],
        ),
        (
            "Gigabyte RTX 4070 Super 12GB Graphics Card",
            "Graphics Cards",
            "Gigabyte",
            2190,
            "Triple-fan 12GB GDDR6X GPU delivering high frame rates at 1440p QHD resolution with ray tracing and quiet cooling for gaming PCs.",
            ["pc_gamer", "creator"],
        ),
        (
            "MSI Gaming X RTX 4070 Ti Super 16GB GPU",
            "Graphics Cards",
            "MSI",
            2990,
            "High-performance 16GB GDDR6X desktop graphics card built for 1440p ultra gaming, 4K workflows, and accelerated video editing.",
            ["pc_gamer", "creator"],
        ),
        (
            "ASUS TUF RTX 4080 Super 16GB Graphics Card",
            "Graphics Cards",
            "ASUS",
            3990,
            "Enthusiast 16GB GDDR6X triple-fan GPU designed for 4K high-refresh gaming, complex 3D rendering, and GPU-accelerated creative software.",
            ["pc_gamer", "creator"],
        ),
        (
            "Sapphire Pulse Radeon RX 7700 XT 12GB GPU",
            "Graphics Cards",
            "AMD",
            1550,
            "12GB GDDR6 desktop gaming graphics card with dual-fan cooling and strong raster performance for 1440p PC gaming builds.",
            ["pc_gamer"],
        ),
        (
            "Gigabyte Radeon RX 7800 XT 16GB Graphics Card",
            "Graphics Cards",
            "Gigabyte",
            1890,
            "16GB GDDR6 triple-fan desktop GPU providing generous video memory and high frame rates for modern 1440p gaming monitors.",
            ["pc_gamer"],
        ),
        # --- SSDs (7) ---
        (
            "Samsung 990 Pro 1TB NVMe M.2 SSD",
            "SSDs",
            "Samsung",
            360,
            "Ultra-fast 1TB PCIe 4.0 NVMe M.2 internal SSD with up to 7450 MB/s read speed for rapid game loading, OS boot, and video editing.",
            ["pc_gamer", "creator", "gaming_laptop"],
        ),
        (
            "Samsung 990 Pro 2TB NVMe M.2 SSD",
            "SSDs",
            "Samsung",
            620,
            "High-capacity 2TB PCIe 4.0 NVMe SSD built for large game libraries, 4K video projects, and high-speed workstation storage.",
            ["pc_gamer", "creator"],
        ),
        (
            "Kingston NV2 1TB PCIe 4.0 NVMe SSD",
            "SSDs",
            "Kingston",
            210,
            "Affordable 1TB M.2 NVMe internal solid state drive offering reliable storage upgrades for everyday laptops, gaming laptops, and desktop PCs.",
            ["pc_gamer", "gaming_laptop", "student", "casual"],
        ),
        (
            "WD Black SN850X 1TB Gaming NVMe SSD",
            "SSDs",
            "Western Digital",
            340,
            "1TB PCIe Gen4 gaming SSD with 7300 MB/s sequential reads and Game Mode optimization for desktop PC builds and gaming laptops.",
            ["pc_gamer", "gaming_laptop"],
        ),
        (
            "Crucial P3 Plus 2TB NVMe M.2 SSD",
            "SSDs",
            "Crucial",
            420,
            "Spacious 2TB Gen4 NVMe internal SSD with fast data transfer speeds for storing games, virtual machines, photos, and project files.",
            ["creator", "pc_gamer", "office"],
        ),
        (
            "Samsung T7 Shield 1TB Portable External SSD",
            "SSDs",
            "Samsung",
            330,
            "Rugged USB 3.2 Gen 2 external portable SSD with 1050 MB/s transfers, water resistance, and compact rubberized body for students and creators.",
            ["creator", "student", "office", "mobile"],
        ),
        (
            "SanDisk Extreme 2TB Portable External SSD",
            "SSDs",
            "SanDisk",
            540,
            "Durable 2TB USB-C portable SSD with fast read/write speeds and IP65 protection for backing up photo shoots, videos, and work archives.",
            ["creator", "office"],
        ),
        # --- RAM (6) ---
        (
            "Corsair Vengeance 32GB DDR5 6000MHz RAM Kit",
            "RAM",
            "Corsair",
            390,
            "Dual-channel 2x16GB DDR5 6000MHz desktop memory kit with aluminum heatspreader and EXPO/XMP profiles for modern gaming and workstation PCs.",
            ["pc_gamer", "creator"],
        ),
        (
            "G.Skill Trident Z5 RGB 32GB DDR5 6400MHz RAM",
            "RAM",
            "G.Skill",
            440,
            "High-speed 2x16GB DDR5 6400MHz desktop RAM with customizable RGB light bar engineered for enthusiast gaming motherboards.",
            ["pc_gamer"],
        ),
        (
            "Kingston Fury Beast 16GB DDR5 5600MHz RAM",
            "RAM",
            "Kingston",
            220,
            "Reliable 2x8GB DDR5 desktop memory kit with low-profile heatspreader for mid-range gaming and home office desktop builds.",
            ["pc_gamer", "office"],
        ),
        (
            "Corsair Vengeance 64GB DDR5 5600MHz Creator RAM",
            "RAM",
            "Corsair",
            690,
            "High-capacity 2x32GB DDR5 desktop memory kit ideal for 4K video editing, Docker containers, machine learning, and 3D rendering.",
            ["creator"],
        ),
        (
            "Kingston Fury Beast 32GB DDR4 3200MHz RAM",
            "RAM",
            "Kingston",
            245,
            "Cost-effective 2x16GB DDR4 3200MHz desktop memory upgrade with automatic plug-and-play speed for older gaming and office PCs.",
            ["pc_gamer", "office"],
        ),
        (
            "Crucial 16GB DDR5 5600MHz Laptop SODIMM RAM",
            "RAM",
            "Crucial",
            185,
            "Single 16GB DDR5 laptop memory module for expanding RAM in gaming laptops and thin productivity notebooks.",
            ["gaming_laptop", "office", "student"],
        ),
        # --- Computer Accessories (8) ---
        (
            "Anker 7-in-1 USB-C Hub Adapter",
            "Computer Accessories",
            "Anker",
            145,
            "Compact aluminum USB-C hub with 4K HDMI, 100W power delivery pass-through, SD card reader, and USB 3.0 ports for laptops and tablets.",
            ["office", "creator", "student", "mobile"],
        ),
        (
            "Ugreen Nexode 65W GaN USB-C Fast Charger",
            "Computer Accessories",
            "Ugreen",
            120,
            "Compact 3-port 65W GaN wall charger supporting fast USB-C charging for laptops, tablets, smartphones, and earbuds while traveling.",
            ["mobile", "student", "office", "casual"],
        ),
        (
            "Logitech C920s Pro HD 1080p Webcam",
            "Computer Accessories",
            "Logitech",
            235,
            "Full HD 1080p USB webcam with glass lens, dual stereo microphones, automatic light correction, and privacy shutter for remote meetings and classes.",
            ["office", "student"],
        ),
        (
            "Anker PowerCore 20000mAh USB-C Power Bank",
            "Computer Accessories",
            "Anker",
            165,
            "High-capacity 20000mAh portable power bank with fast USB-C charging to keep smartphones, tablets, and earbuds powered all day.",
            ["mobile", "student", "casual"],
        ),
        (
            "DeepCool Laptop Cooling Pad with RGB Fans",
            "Computer Accessories",
            "DeepCool",
            95,
            "Ergonomic ventilated laptop cooling stand with dual quiet fans, adjustable height angles, and USB pass-through for gaming laptops.",
            ["gaming_laptop"],
        ),
        (
            "SteelSeries QcK Large Gaming Mouse Pad",
            "Computer Accessories",
            "SteelSeries",
            55,
            "Micro-woven cloth gaming mouse pad with non-slip rubber base providing smooth tracking precision for optical and laser gaming mice.",
            ["pc_gamer", "gaming_laptop"],
        ),
        (
            "Ugreen Ergonomic Aluminum Laptop Stand",
            "Computer Accessories",
            "Ugreen",
            85,
            "Foldable ventilated aluminum desk stand that raises 13 to 16-inch laptops to eye level for healthier posture during office work and study.",
            ["office", "student", "creator"],
        ),
        (
            "Dell WD19S 130W USB-C Docking Station",
            "Computer Accessories",
            "Dell",
            580,
            "Professional USB-C office docking station with dual DisplayPort, HDMI, Ethernet, and rapid power delivery for single-cable laptop workstation setups.",
            ["office", "creator"],
        ),
        # --- Tablets (6) ---
        (
            "Apple iPad Air 11 M2 128GB Tablet",
            "Tablets",
            "Apple",
            2190,
            "11-inch Liquid Retina tablet with Apple M2 chip, Apple Pencil support, USB-C, and crisp stereo speakers for note-taking, drawing, and media.",
            ["mobile", "student", "creator"],
        ),
        (
            "Apple iPad 10th Gen 64GB Tablet",
            "Tablets",
            "Apple",
            1290,
            "10.9-inch everyday tablet with colorful display, USB-C port, landscape front camera, and smooth performance for students and home entertainment.",
            ["student", "mobile", "casual"],
        ),
        (
            "Samsung Galaxy Tab S9 128GB Tablet",
            "Tablets",
            "Samsung",
            2350,
            "11-inch 120Hz Dynamic AMOLED tablet with included S Pen stylus, IP68 water resistance, and DeX desktop mode for study and mobile productivity.",
            ["mobile", "student", "office"],
        ),
        (
            "Samsung Galaxy Tab S9 FE Tablet with S Pen",
            "Tablets",
            "Samsung",
            1390,
            "10.9-inch 90Hz student tablet with included S Pen stylus, long battery life, and microSD expansion for university notes and PDF reading.",
            ["student", "casual"],
        ),
        (
            "Xiaomi Pad 6 256GB Tablet",
            "Tablets",
            "Xiaomi",
            1150,
            "11-inch 144Hz WQHD metal-body Android tablet with Snapdragon processor, quad speakers, and fast charging for media, reading, and study.",
            ["student", "mobile", "casual"],
        ),
        (
            "Lenovo Tab P12 12.7-inch Study Tablet",
            "Tablets",
            "Lenovo",
            1090,
            "Large 12.7-inch 3K display tablet with included stylus pen, split-screen reading mode, and quad JBL speakers for lectures and entertainment.",
            ["student", "casual", "office"],
        ),
    ]

    rows = []
    tag_map = {}
    for idx, item in enumerate(catalog, start=1):
        pid = f"P{idx:03d}"
        name, category, brand, price_gel, description, tags = item
        rows.append(
            {
                "product_id": pid,
                "product_name": name,
                "category": category,
                "brand": brand,
                "price_gel": price_gel,
                "description": description,
            }
        )
        tag_map[pid] = tags

    products_df = pd.DataFrame(rows)
    return products_df, tag_map


def generate_interactions(products_df, tag_map, num_users=200, seed=RANDOM_SEED):
    """Simulate realistic chronological customer views and purchases."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    # Customer interest groups and their approximate proportions
    personas = [
        ("pc_gamer", 0.17),
        ("gaming_laptop", 0.15),
        ("office", 0.19),
        ("student", 0.16),
        ("mobile", 0.14),
        ("creator", 0.11),
        ("casual", 0.08),
    ]
    persona_names = [p[0] for p in personas]
    persona_probs = [p[1] for p in personas]

    all_product_ids = products_df["product_id"].tolist()
    brand_by_pid = dict(zip(products_df["product_id"], products_df["brand"]))

    # Pre-group products by interest tag
    products_by_tag = {}
    for tag in persona_names:
        products_by_tag[tag] = [pid for pid, tags in tag_map.items() if tag in tags]

    # Assign mild global popularity weights so some items are naturally more popular
    global_pop = rng.lognormal(mean=0.0, sigma=0.45, size=len(all_product_ids))
    pop_map = dict(zip(all_product_ids, global_pop))

    start_date = datetime(2026, 6, 1, 9, 0, 0)
    total_days = 180

    interaction_rows = []

    for u_idx in range(1, num_users + 1):
        user_id = f"U{u_idx:03d}"
        persona = rng.choice(persona_names, p=persona_probs)

        # Each customer has 1-2 slightly preferred brands within their interest pool
        preferred_pool = products_by_tag[persona]
        pool_brands = sorted({brand_by_pid[pid] for pid in preferred_pool})
        fav_brands = set(py_rng.sample(pool_brands, k=min(2, len(pool_brands))))

        # Build sampling weights over preferred products and non-preferred products
        pref_weights = np.array(
            [
                pop_map[pid] * (1.8 if brand_by_pid[pid] in fav_brands else 1.0)
                for pid in preferred_pool
            ],
            dtype=float,
        )
        pref_weights /= pref_weights.sum()

        other_pool = [pid for pid in all_product_ids if pid not in preferred_pool]
        other_weights = np.array([pop_map[pid] for pid in other_pool], dtype=float)
        other_weights /= other_weights.sum()

        # Each user has 14 to 22 shopping sessions spread chronologically over 180 days
        num_sessions = int(rng.integers(14, 23))
        session_offsets = sorted(rng.uniform(0, total_days * 24 * 60, size=num_sessions))

        purchased_already = set()
        viewed_already = []

        for offset_minutes in session_offsets:
            session_time = start_date + timedelta(minutes=float(offset_minutes))

            # 83% chance to browse within customer's interest group, 17% random discovery
            in_interest = rng.random() < 0.83

            # Small chance to revisit a recently viewed product instead of picking a new one
            if viewed_already and rng.random() < 0.12:
                pid = py_rng.choice(viewed_already)
                in_interest = pid in preferred_pool
            elif in_interest:
                pid = str(rng.choice(preferred_pool, p=pref_weights))
            else:
                pid = str(rng.choice(other_pool, p=other_weights))

            # Record a product view (weight = 1)
            interaction_rows.append(
                {
                    "user_id": user_id,
                    "product_id": pid,
                    "interaction_type": "view",
                    "timestamp": session_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "interaction_weight": 1,
                }
            )
            if pid not in viewed_already:
                viewed_already.append(pid)

            # Decide if the customer buys the product during this session (weight = 3)
            # Avoid buying the exact same electronics item twice
            if pid not in purchased_already:
                buy_prob = 0.36 if in_interest else 0.10
                if rng.random() < buy_prob:
                    buy_time = session_time + timedelta(minutes=int(rng.integers(3, 35)))
                    interaction_rows.append(
                        {
                            "user_id": user_id,
                            "product_id": pid,
                            "interaction_type": "purchase",
                            "timestamp": buy_time.strftime("%Y-%m-%d %H:%M:%S"),
                            "interaction_weight": 3,
                        }
                    )
                    purchased_already.add(pid)

    interactions_df = pd.DataFrame(interaction_rows)
    interactions_df = interactions_df.sort_values(
        by=["timestamp", "user_id", "interaction_weight"]
    ).reset_index(drop=True)
    return interactions_df


def main():
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    data_dir.mkdir(exist_ok=True)

    products_df, tag_map = create_products()
    interactions_df = generate_interactions(
        products_df, tag_map, num_users=200, seed=RANDOM_SEED
    )

    products_path = data_dir / "products.csv"
    interactions_path = data_dir / "interactions.csv"

    products_df.to_csv(products_path, index=False)
    interactions_df.to_csv(interactions_path, index=False)

    num_views = int((interactions_df["interaction_type"] == "view").sum())
    num_purchases = int((interactions_df["interaction_type"] == "purchase").sum())

    print("Simulated dataset generated successfully.")
    print(f"Products: {len(products_df)} ({products_df['category'].nunique()} categories)")
    print(f"Customers: {interactions_df['user_id'].nunique()}")
    print(f"Total interactions: {len(interactions_df)} (views={num_views}, purchases={num_purchases})")
    print(f"Saved to: {products_path} and {interactions_path}")


if __name__ == "__main__":
    main()
