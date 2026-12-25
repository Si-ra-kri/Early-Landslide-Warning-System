import { expect, test } from '@playwright/test';

test('shows honesty banner and loads zones via offline fallback when API is absent', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByText('RESEARCH PROTOTYPE')).toBeVisible();
  await expect(page.getByText(/Not an official warning service/i)).toBeVisible();

  // Wait for either live API data or the explicit offline snapshot fallback button
  const offlineBtn = page.getByRole('button', { name: /offline snapshot/i });
  if (await offlineBtn.isVisible({ timeout: 10_000 }).catch(() => false)) {
    await offlineBtn.click();
  }

  await expect(page.locator('.leaflet-container')).toBeVisible({ timeout: 15_000 });
  await expect(page.getByText(/737/)).toBeVisible();

  // Open Science tab and verify headings
  await page.getByRole('button', { name: /Model & Data Honesty/i }).click();
  await expect(page.getByText(/Spatial Cross-Validation Susceptibility Model/i)).toBeVisible();
  await expect(page.getByText(/NASA IMERG vs Open-Meteo Bias Check/i)).toBeVisible();
});
