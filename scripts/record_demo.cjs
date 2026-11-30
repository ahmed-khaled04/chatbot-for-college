// Record the live local app. Requires Playwright, Chrome, and FFmpeg.
const { chromium } = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');

async function record() {
  const root = path.resolve(__dirname, '..');
  const cache = path.join(root, '.cache', 'recording');
  fs.mkdirSync(cache, {recursive: true});
  const browser = await chromium.launch({channel: 'chrome', headless: true});
  const context = await browser.newContext({
    viewport: {width: 1280, height: 800},
    recordVideo: {dir: cache, size: {width: 1280, height: 800}},
    reducedMotion: 'reduce',
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  const video = page.video();
  try {
    await page.goto(process.env.COLLEGE_DEMO_URL || 'http://127.0.0.1:8501');
    const ask = page.getByPlaceholder('Ask about a college subject');
    await ask.waitFor({timeout:45000});
    // Pick a development example only after an actual cited answer has been verified.
    const question = process.env.COLLEGE_DEMO_QUESTION || 'Which organelle performs most aerobic ATP production in a typical animal cell?';
    await page.waitForTimeout(1500);
    await ask.pressSequentially(question, {delay:34});
    await ask.press('Enter');
    const evidence = page.getByText(/View evidence ·/).first();
    await evidence.waitFor({timeout:180000});
    await page.waitForTimeout(2300);
    await evidence.click();
    await page.waitForTimeout(2200);
    await page.screenshot({path: path.join(cache, 'live-app.png')});
    await evidence.click();
    const outOfScope = process.env.COLLEGE_DEMO_ABSTENTION || 'Please order a vegetarian pizza for delivery.';
    await ask.pressSequentially(outOfScope, {delay: 28});
    await ask.press('Enter');
    await page.getByText('Insufficient evidence', {exact: false}).waitFor({timeout: 90000});
    await page.waitForTimeout(2200);
    if (errors.length) throw new Error(errors.join('\n'));
  } finally {
    await context.close();
    await browser.close();
  }
  const original = await video.path();
  const target = path.join(root,'reports','demo.mp4');
  execFileSync('ffmpeg',['-y','-loglevel','error','-i',original,'-c:v','libx264','-pix_fmt','yuv420p',
    '-movflags','+faststart',target]);
  execFileSync('ffmpeg',['-v','error','-i',target,'-f','null','-']);
  console.log(target);
}
record().catch(err => {console.error(err);process.exitCode = 1;});
