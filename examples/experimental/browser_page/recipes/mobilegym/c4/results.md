# C4: MobileGym reward through the browser-page backend vs MobileGym's own runner

Template `mobilegym-6b58e9422c`, MobileGym `5fbd3f34be`. 53 cases: 24 known-good and 29 known-bad by the reference's own verdict, 0 failed. Equal rewards: 53/53; equal signals: 53/53; same task instance and step limit: 53/53.

MobileGymEnv's context args equal the adapter's DEVICE: True. WebGL in the page server's Chromium: True.

| # | task | state | ending | known | reference | backend | equal | instance |
|---|---|---|---|---|---|---|---|---|
| 1 | alipay.AnalyzeSpending | good | COMPLETE | good | 1 | 1 | yes | yes |
| 2 | alipay.CalculateMonthlyExpenseTrend | good | COMPLETE | good | 1 | 1 | yes | yes |
| 3 | alipay.CheckBalance | good | COMPLETE | good | 1 | 1 | yes | yes |
| 4 | alipay.CheckDailyIncome | good | COMPLETE | good | 1 | 1 | yes | yes |
| 5 | alipay.CheckLatestMessageContent | good | COMPLETE | good | 1 | 1 | yes | yes |
| 6 | alipay.CheckUnreadMessageCount | good | COMPLETE | good | 1 | 1 | yes | yes |
| 7 | alipay.CountLargeTransferIncomes | good | COMPLETE | good | 1 | 1 | yes | yes |
| 8 | alipay.FindLargestTransferPartner | good | COMPLETE | good | 1 | 1 | yes | yes |
| 9 | alipay.MonthlyIncomeByCounterparty | good | COMPLETE | good | 1 | 1 | yes | yes |
| 10 | alipay.SearchTransferRecords | good | COMPLETE | good | 1 | 1 | yes | yes |
| 11 | bilibili.SearchUserFollowerCountTask | good | COMPLETE | good | 1 | 1 | yes | yes |
| 12 | bilibili.VideoAnswerOnlineTask | good | COMPLETE | good | 1 | 1 | yes | yes |
| 13 | account.WechatAccountCancellation | good | COMPLETE | good | 1 | 1 | yes | yes |
| 14 | alipay.ConfigureLanguageAndFastPay | good | COMPLETE | good | 1 | 1 | yes | yes |
| 15 | alipay.DisableAllNotifications | good | COMPLETE | good | 1 | 1 | yes | yes |
| 16 | alipay.EnableDarkMode | good | COMPLETE | good | 1 | 1 | yes | yes |
| 17 | alipay.EnableRefreshSound | good | COMPLETE | good | 1 | 1 | yes | yes |
| 18 | alipay.SetFontSizeLevel | good | COMPLETE | good | 1 | 1 | yes | yes |
| 19 | bilibili.SetSexTask | good | COMPLETE | good | 1 | 1 | yes | yes |
| 20 | bilibili.UpdateNicknameTask | good | COMPLETE | good | 1 | 1 | yes | yes |
| 21 | bilibili.UpdateSignTask | good | COMPLETE | good | 1 | 1 | yes | yes |
| 22 | calendar.ChangeDefaultReminder | good | COMPLETE | good | 1 | 1 | yes | yes |
| 23 | calendar.ConfigAllReminders | good | COMPLETE | good | 1 | 1 | yes | yes |
| 24 | calendar.ToggleShowWeekNumber | good | COMPLETE | good | 1 | 1 | yes | yes |
| 25 | bilibili.VideoCommentContainsAnswerLocationTask | none | COMPLETE | bad | 0 | 0 | yes | yes |
| 26 | bilibili.VideoCommentContainsAnswerUidTask | none | COMPLETE | bad | 0 | 0 | yes | yes |
| 27 | bilibili.ViewFavoritesFolderCountTask | none | COMPLETE | bad | 0 | 0 | yes | yes |
| 28 | bilibili.ViewProfileStatTask | none | COMPLETE | bad | 0 | 0 | yes | yes |
| 29 | ebay.SortSearchResults | none | COMPLETE | bad | 0 | 0 | yes | yes |
| 30 | ebay.SwitchTheme | none | COMPLETE | bad | 0 | 0 | yes | yes |
| 31 | map.DarkModeSettings | none | COMPLETE | bad | 0 | 0 | yes | yes |
| 32 | map.ModifyMultiSettings | none | COMPLETE | bad | 0 | 0 | yes | yes |
| 33 | calendar.CalculateDateInterval | wrong_answer | COMPLETE | bad | 0 | 0 | yes | yes |
| 34 | calendar.CompareScheduleDensity | wrong_answer | COMPLETE | bad | 0 | 0 | yes | yes |
| 35 | calendar.DateCalcForward | wrong_answer | COMPLETE | bad | 0 | 0 | yes | yes |
| 36 | calendar.QueryFirstEventOnDate | wrong_answer | COMPLETE | bad | 0 | 0 | yes | yes |
| 37 | calendar.QueryHolidayLength | wrong_answer | COMPLETE | bad | 0 | 0 | yes | yes |
| 38 | tencent_meeting.FindMeetingWithMostParticipants | partial | COMPLETE | bad | 0.4 | 0.4 | yes | yes |
| 39 | reddit.Reddit_AdvancedPrivacyToggles | partial | COMPLETE | bad | 0.2667 | 0.2667 | yes | yes |
| 40 | reddit.Reddit_TurnOffMatureContentButKeepUnblurred | partial | COMPLETE | bad | 0.4 | 0.4 | yes | yes |
| 41 | tencent_meeting.ConfigAudioSettings | partial | COMPLETE | bad | 0.4 | 0.4 | yes | yes |
| 42 | tencent_meeting.ConfigPrivacySettings | partial | COMPLETE | bad | 0.4 | 0.4 | yes | yes |
| 43 | alipay.AnalyzeSpending | good | ABORT | bad | 1 | 1 | yes | yes |
| 44 | alipay.CalculateMonthlyExpenseTrend | good | ABORT | bad | 1 | 1 | yes | yes |
| 45 | account.WechatAccountCancellation | good | ABORT | bad | 1 | 1 | yes | yes |
| 46 | alipay.CheckBalance | good | REPETITIVE_LOOP | bad | 0.5 | 0.5 | yes | yes |
| 47 | alipay.ConfigureLanguageAndFastPay | good | REPETITIVE_LOOP | bad | 0.5 | 0.5 | yes | yes |
| 48 | alipay.DisableAllNotifications | good | REPETITIVE_LOOP | bad | 0.5 | 0.5 | yes | yes |
| 49 | alipay.CheckBalance | good | MAX_STEPS | bad | 0.5 | 0.5 | yes | yes |
| 50 | alipay.CheckDailyIncome | good | MAX_STEPS | bad | 0.5 | 0.5 | yes | yes |
| 51 | alipay.EnableDarkMode | side_effect | COMPLETE | bad | 0.8 | 0.8 | yes | yes |
| 52 | alipay.EnableRefreshSound | side_effect | COMPLETE | bad | 0.8 | 0.8 | yes | yes |
| 53 | alipay.SetFontSizeLevel | side_effect | COMPLETE | bad | 0.8 | 0.8 | yes | yes |
